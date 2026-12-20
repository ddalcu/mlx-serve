//! The language model's stages as the reference drives them (`acemusic/lm/stages.py`, `lm/contract.py`,
//! `lm/conditions.py`, `options.py`): the plan (a YAML block between <think> and </think>: bpm, caption, duration,
//! keyscale, language, timesignature), an optional ABC score stage (`<abc>...</abc>`, planned or given for a cover),
//! then the music tokens (25 per second), then the DiT's two condition texts.
//!
//! - The prompt is byte-identical to the reference's (`build_chat_prompt` with `use_abc: false|true`).
//! - Values the request gives (or a cover score's header defaults: bpm, keyscale, timesignature) are written into
//!   the plan as the model writes it (`given_plan_prefix`): where the plan departs from one, it is cut there, the
//!   field written as given, and the model goes on.
//! - A plan that does not close or does not parse is drawn again (five tries, each with its own seed).
//! - Sampling per stage is the reference's default (`options.SAMPLING_DEFAULTS`) with its truncation rule (top-k with
//!   lowest-id ties, then top-p on the renormalized rest) and window penalty. The draws are this engine's own seeded
//!   generator, so a seed is reproducible here, not across implementations.
//!
//! Not ported: py3langid (a plan with no language falls back to the request's `vocal_language`, else "en").

const std = @import("std");

pub const SYSTEM_PROMPT = "# Instruction\nGenerate audio semantic tokens based on the given conditions:";
pub const MUSIC_RATE_HZ = 25;
pub const MAX_DURATION_SECONDS = 600;
pub const MIN_AUTOMATIC_SECONDS = 30;
pub const PLAN_LIMIT = 1024;
pub const ABC_LIMIT = 8192;
/// Byte bound derived from `ABC_LIMIT` so oversized scores are rejected before tokenization.
pub const MAX_ABC_BYTES: usize = ABC_LIMIT * 4;
pub const PLAN_TRIES = 5;
/// A plan cut and continued at a given field more often than this is given up on.
pub const MAX_FORCED = 12;
pub const RETRY_SEED_STRIDE: u64 = 1_000_003;
pub const MAX_USER_CHARS = 4096;

pub const PLAN_FIELDS = [_][]const u8{ "bpm", "caption", "duration", "keyscale", "language", "timesignature" };

pub const Sampling = struct {
    temperature: f32,
    top_k: u32,
    top_p: f32,
    penalty: f32,
    window: u32,

    pub const plan: Sampling = .{ .temperature = 1.0, .top_k = 30, .top_p = 0.9, .penalty = 1.0, .window = 0 };
    pub const abc: Sampling = .{ .temperature = 0.7, .top_k = 30, .top_p = 0.9, .penalty = 1.005, .window = 100 };
    pub const music: Sampling = .{ .temperature = 1.0, .top_k = 100, .top_p = 0.95, .penalty = 1.2, .window = 50 };
};

// ── prompt ──

fn isSpace(c: u8) bool {
    return c == ' ' or c == '\t' or c == '\n' or c == '\r' or c == 0x0b or c == 0x0c;
}

fn strip(s: []const u8) []const u8 {
    var lo: usize = 0;
    var hi: usize = s.len;
    while (lo < hi and isSpace(s[lo])) lo += 1;
    while (hi > lo and isSpace(s[hi - 1])) hi -= 1;
    return s[lo..hi];
}

/// `contract.is_instrumental_lyric`: nothing but blank lines, `[*]`, and lines of [section] tags (optionally after
/// [mm:ss] stamps).
pub fn isInstrumental(lyrics: []const u8) bool {
    var it = std.mem.splitScalar(u8, lyrics, '\n');
    while (it.next()) |raw| {
        const line = strip(raw);
        if (line.len == 0) continue;
        if (isStarTag(line)) continue;
        if (isTagLine(line)) continue;
        return false;
    }
    return true;
}

fn isStarTag(line: []const u8) bool {
    if (line.len < 3 or line[0] != '[' or line[line.len - 1] != ']') return false;
    return std.mem.eql(u8, strip(line[1 .. line.len - 1]), "*");
}

/// `(?:\[\d{1,2}:\d{2}\]\s*)*(?:\[[^]]+\]\s*)+`, whole line.
fn isTagLine(line: []const u8) bool {
    var i: usize = 0;
    var tags: usize = 0;
    while (i < line.len) {
        if (line[i] != '[') return false;
        const close = std.mem.indexOfScalarPos(u8, line, i + 1, ']') orelse return false;
        if (close == i + 1) return false;
        i = close + 1;
        tags += 1;
        while (i < line.len and isSpace(line[i])) i += 1;
    }
    return tags > 0;
}

/// `contract.prepare_user_prompt`: the caption stripped, the lyrics' lines stripped (or "[Instrumental]"), cut to
/// 4096 characters.
pub fn userPrompt(a: std.mem.Allocator, caption_in: []const u8, lyrics_in: []const u8) ![]u8 {
    const caption = strip(caption_in);
    if (caption.len == 0) return error.EmptyCaption;
    var lyrics: std.ArrayList(u8) = .empty;
    defer lyrics.deinit(a);
    {
        // \r\n and \r -> \n, then every line stripped (`splitlines` drops one trailing line break).
        var norm: std.ArrayList(u8) = .empty;
        defer norm.deinit(a);
        var i: usize = 0;
        while (i < lyrics_in.len) : (i += 1) {
            const c = lyrics_in[i];
            if (c == '\r') {
                try norm.append(a, '\n');
                if (i + 1 < lyrics_in.len and lyrics_in[i + 1] == '\n') i += 1;
            } else try norm.append(a, c);
        }
        var body = norm.items;
        if (body.len > 0 and body[body.len - 1] == '\n') body = body[0 .. body.len - 1];
        if (body.len > 0) {
            var it = std.mem.splitScalar(u8, body, '\n');
            var first = true;
            while (it.next()) |line| {
                if (!first) try lyrics.append(a, '\n');
                first = false;
                try lyrics.appendSlice(a, strip(line));
            }
        }
    }
    const lyric_text: []const u8 = if (isInstrumental(lyrics.items)) "[Instrumental]" else lyrics.items;
    const full = try std.fmt.allocPrint(a, "# Caption\n{s}\n\n# Lyric\n{s}\n", .{ caption, lyric_text });
    // Python slices characters, not bytes.
    var chars: usize = 0;
    var cut: usize = 0;
    while (cut < full.len and chars < MAX_USER_CHARS) : (chars += 1) {
        cut += std.unicode.utf8ByteSequenceLength(full[cut]) catch 1;
    }
    if (cut >= full.len) return full;
    defer a.free(full);
    return a.dupe(u8, full[0..@min(cut, full.len)]);
}

/// `contract.build_chat_prompt(user + "\n\n# Reference\nnone\nuse_abc: false|true")`.
pub fn chatPrompt(a: std.mem.Allocator, user: []const u8, use_abc: bool) ![]u8 {
    return std.fmt.allocPrint(a, "<|im_start|>system\n{s}<|im_end|>\n<|im_start|>user\n{s}\n\n# Reference\nnone\nuse_abc: {s}<|im_end|>\n<|im_start|>assistant\n", .{
        SYSTEM_PROMPT,
        user,
        if (use_abc) "true" else "false",
    });
}

// ── ABC score helpers ──

pub const SCORE_TOO_LONG_MSG = "'abc' exceeds the 32 KiB / 8192-token score limit";

pub const ScoreValidation = union(enum) {
    ok: []const u8,
    err: []const u8,
};

/// Validates a caller-supplied ABC score and returns its completed prefix (borrowing `raw`).
/// Error strings are static.
pub fn validateScore(raw: []const u8) ScoreValidation {
    const trimmed = strip(raw);
    if (trimmed.len > MAX_ABC_BYTES) return .{ .err = SCORE_TOO_LONG_MSG };
    if (std.mem.indexOf(u8, trimmed, "</abc>") != null) return .{ .err = "'abc' must not contain '</abc>'" };
    if (std.mem.indexOf(u8, trimmed, "<|im_end|>") != null) return .{ .err = "'abc' must not contain '<|im_end|>'" };
    const complete = completedAbcPrefix(trimmed);
    if (complete.len == 0) return .{ .err = "'abc' needs a K: header and at least one complete bar" };
    return .{ .ok = complete };
}

/// `stages.completed_abc_prefix`: slice through the last complete measure separator after the `K:` header,
/// ignoring comment/header lines and quoted chord symbols. Returns empty when no `K:` header or playable bar exists.
pub fn completedAbcPrefix(text: []const u8) []const u8 {
    // Locate `^K:[^\n]*\n`.
    var header_end: ?usize = null;
    var pos: usize = 0;
    while (pos < text.len) {
        const nl = std.mem.indexOfScalarPos(u8, text, pos, '\n') orelse break;
        if (nl - pos >= 2 and text[pos] == 'K' and text[pos + 1] == ':') {
            header_end = nl + 1;
            break;
        }
        pos = nl + 1;
    }
    const start = header_end orelse return "";
    const body = text[start..];

    var boundary: ?usize = null;
    var has_note = false;
    var has_note_before_boundary = false;
    var i: usize = 0;
    while (i < body.len) {
        const line_end = std.mem.indexOfScalarPos(u8, body, i, '\n') orelse body.len;
        const line = body[i..line_end];
        // Skip header/comment lines (`^\s*(?:%|[A-Za-z]:)`).
        var k: usize = 0;
        while (k < line.len and (line[k] == ' ' or line[k] == '\t' or line[k] == '\r')) k += 1;
        const skip_line = (k < line.len and line[k] == '%') or
            (k + 1 < line.len and std.ascii.isAlphabetic(line[k]) and line[k + 1] == ':');
        if (!skip_line) {
            var j: usize = 0;
            while (j < line.len) {
                const c = line[j];
                if (c == '%') break;
                if (c == '"') {
                    if (std.mem.indexOfScalarPos(u8, line, j + 1, '"')) |close| {
                        j = close + 1;
                        continue;
                    }
                    j += 1;
                    continue;
                }
                if (c == '|') {
                    var end = j + 1;
                    if (end < line.len and (line[end] == '|' or line[end] == ']' or line[end] == ':')) end += 1;
                    boundary = i + end;
                    has_note_before_boundary = has_note;
                    j = end;
                    continue;
                }
                if (c == ':' and j + 1 < line.len and line[j + 1] == '|') {
                    boundary = i + j + 2;
                    has_note_before_boundary = has_note;
                    j += 2;
                    continue;
                }
                if ((c >= 'A' and c <= 'G') or (c >= 'a' and c <= 'g') or c == 'z' or c == 'Z') has_note = true;
                j += 1;
            }
        }
        if (line_end == body.len) break;
        i = line_end + 1;
    }
    const b = boundary orelse return "";
    if (!has_note_before_boundary) return "";
    return text[0 .. start + b];
}

/// Key, metre and tempo parsed from an ABC score's headers (`options.score_metas`), in the plan's spelling.
pub const ScoreMeta = struct {
    bpm: ?[]const u8 = null,
    keyscale: ?[]const u8 = null,
    timesignature: ?[]const u8 = null,
};

pub fn scoreMetas(a: std.mem.Allocator, abc: []const u8) !ScoreMeta {
    var out: ScoreMeta = .{};
    var it = std.mem.splitScalar(u8, abc, '\n');
    while (it.next()) |raw| {
        const line = std.mem.trimEnd(u8, raw, "\r");
        if (line.len < 2 or line[1] != ':') continue;
        const val = std.mem.trim(u8, line[2..], " \t");
        switch (line[0]) {
            'K' => if (out.keyscale == null) {
                out.keyscale = try parseAbcKey(a, val);
            },
            'M' => if (out.timesignature == null) {
                out.timesignature = try parseAbcMeter(a, val);
            },
            'Q' => if (out.bpm == null) {
                out.bpm = try parseAbcTempo(a, val);
            },
            else => {},
        }
    }
    return out;
}

fn parseAbcKey(a: std.mem.Allocator, val: []const u8) !?[]const u8 {
    if (val.len == 0 or val[0] < 'A' or val[0] > 'G') return null;
    var i: usize = 1;
    var acc: []const u8 = "";
    if (i < val.len and (val[i] == '#' or val[i] == 'b')) {
        acc = if (val[i] == 'b') "♭" else "#";
        i += 1;
    }
    const rem = std.mem.trimStart(u8, val[i..], " \t");
    const mode: []const u8 = if (rem.len == 0 or std.mem.eql(u8, rem, "maj") or std.mem.eql(u8, rem, "major"))
        "major"
    else if (std.mem.eql(u8, rem, "m") or std.mem.eql(u8, rem, "min") or std.mem.eql(u8, rem, "minor"))
        "minor"
    else
        return null;
    return try std.fmt.allocPrint(a, "{c}{s} {s}", .{ val[0], acc, mode });
}

fn parseAbcMeter(a: std.mem.Allocator, val: []const u8) !?[]const u8 {
    const slash = std.mem.indexOfScalar(u8, val, '/') orelse return null;
    const num = val[0..slash];
    const den = val[slash + 1 ..];
    if (num.len == 0 or den.len == 0) return null;
    for (num) |c| if (!std.ascii.isDigit(c)) return null;
    for (den) |c| if (!std.ascii.isDigit(c)) return null;
    return try a.dupe(u8, num);
}

fn parseAbcTempo(a: std.mem.Allocator, val: []const u8) !?[]const u8 {
    const eq = std.mem.indexOfScalar(u8, val, '=') orelse return null;
    const lhs = std.mem.trim(u8, val[0..eq], " \t");
    const rhs = std.mem.trim(u8, val[eq + 1 ..], " \t");
    const slash = std.mem.indexOfScalar(u8, lhs, '/') orelse return null;
    const num = std.fmt.parseInt(u32, lhs[0..slash], 10) catch return null;
    const den = std.fmt.parseInt(u32, lhs[slash + 1 ..], 10) catch return null;
    if (num == 0 or den == 0) return null;
    const raw = std.fmt.parseFloat(f64, rhs) catch return null;
    if (!std.math.isFinite(raw) or raw <= 0) return null;
    const bpm = raw * 4.0 * @as(f64, @floatFromInt(num)) / @as(f64, @floatFromInt(den));
    if (!std.math.isFinite(bpm) or bpm <= 0) return null;
    if (bpm == @trunc(bpm) and bpm < 1e9) {
        return try std.fmt.allocPrint(a, "{d}", .{@as(u64, @intFromFloat(bpm))});
    }
    return try std.fmt.allocPrint(a, "{d:.1}", .{bpm});
}

// ── the plan ──

/// The request's own values for plan fields, as text the plan would hold.
pub const Given = struct {
    bpm: ?[]const u8 = null,
    duration: ?[]const u8 = null,
    keyscale: ?[]const u8 = null,
    timesignature: ?[]const u8 = null,

    pub fn get(g: Given, key: []const u8) ?[]const u8 {
        if (std.mem.eql(u8, key, "bpm")) return g.bpm;
        if (std.mem.eql(u8, key, "duration")) return g.duration;
        if (std.mem.eql(u8, key, "keyscale")) return g.keyscale;
        if (std.mem.eql(u8, key, "timesignature")) return g.timesignature;
        return null;
    }
};

/// `extract_cot`: the plan through its "</think>", or null when it never closes.
pub fn extractPlan(text: []const u8) ?[]const u8 {
    const at = std.mem.indexOf(u8, text, "</think>") orelse return null;
    return text[0 .. at + "</think>".len];
}

const Field = struct { start: usize, key: []const u8, value: []const u8 };

/// Lines matching `^([a-z_]+):(.*)$`.
fn planFields(a: std.mem.Allocator, text: []const u8) ![]Field {
    var out: std.ArrayList(Field) = .empty;
    errdefer out.deinit(a);
    var start: usize = 0;
    while (start <= text.len) {
        const end = std.mem.indexOfScalarPos(u8, text, start, '\n') orelse text.len;
        const line = text[start..end];
        var k: usize = 0;
        while (k < line.len and ((line[k] >= 'a' and line[k] <= 'z') or line[k] == '_')) k += 1;
        if (k > 0 and k < line.len and line[k] == ':') try out.append(a, .{ .start = start, .key = line[0..k], .value = strip(line[k + 1 ..]) });
        if (end == text.len) break;
        start = end + 1;
    }
    return out.toOwnedSlice(a);
}

fn fieldIndex(key: []const u8) ?usize {
    for (PLAN_FIELDS, 0..) |f, i| if (std.mem.eql(u8, f, key)) return i;
    return null;
}

/// `given_plan_prefix`: the plan cut at the first given field that is missing or written differently, with that field
/// written as given (caller frees), or null when every given field reads as given.
pub fn givenPlanPrefix(a: std.mem.Allocator, text: []const u8, given: Given) !?[]u8 {
    const fields = try planFields(a, text);
    defer a.free(fields);
    for (PLAN_FIELDS, 0..) |key, key_index| {
        const want = given.get(key) orelse continue;
        var written: ?Field = null;
        for (fields) |f| if (std.mem.eql(u8, f.key, key)) {
            written = f;
            break;
        };
        if (written) |w| if (std.mem.eql(u8, w.value, want)) continue;
        var cut: usize = undefined;
        if (written) |w| {
            cut = w.start;
        } else {
            // A missing field goes before the first field that follows it in the plan's order.
            var later: ?usize = null;
            for (fields) |f| if (fieldIndex(f.key)) |fi| if (fi > key_index) {
                later = if (later) |l| @min(l, f.start) else f.start;
            };
            cut = later orelse (std.mem.indexOf(u8, text, "</think>") orelse text.len);
        }
        return try std.fmt.allocPrint(a, "{s}{s}: {s}\n", .{ text[0..cut], key, want });
    }
    return null;
}

/// The plan's fields `parse_cot_metadata` keeps, as text (owned by the caller's arena).
pub const Plan = struct {
    caption: ?[]const u8 = null,
    bpm: ?[]const u8 = null,
    keyscale: ?[]const u8 = null,
    timesignature: ?[]const u8 = null,
    duration: ?f64 = null,
    language: ?[]const u8 = null,
};

/// A YAML mapping of plain or quoted scalars, the shape the plans take: `key: value`, a value folded over indented
/// continuation lines, or a `|`/`>` block. `parse_cot_metadata`'s field rules: empty, "N/A" and null values are
/// dropped, a caption of "n/a"/"none"/"null" too; the duration must be a finite number.
pub fn parsePlan(a: std.mem.Allocator, plan: []const u8) !Plan {
    var body = plan;
    if (std.mem.indexOf(u8, body, "<think>")) |i| body = body[i + "<think>".len ..];
    if (std.mem.indexOf(u8, body, "</think>")) |i| body = body[0..i];
    var out: Plan = .{};
    var seen_any = false;
    var lines = std.mem.splitScalar(u8, body, '\n');
    var line_buf: std.ArrayList([]const u8) = .empty;
    defer line_buf.deinit(a);
    while (lines.next()) |l| try line_buf.append(a, l);
    var i: usize = 0;
    while (i < line_buf.items.len) : (i += 1) {
        const line = std.mem.trimEnd(u8, line_buf.items[i], " \t\r");
        if (strip(line).len == 0 or strip(line)[0] == '#') continue;
        if (isSpace(line[0])) return error.BadPlanYaml;
        const colon = std.mem.indexOf(u8, line, ":") orelse return error.BadPlanYaml;
        const key = strip(line[0..colon]);
        if (key.len == 0) return error.BadPlanYaml;
        seen_any = true;
        var value: std.ArrayList(u8) = .empty;
        defer value.deinit(a);
        const head = strip(line[colon + 1 ..]);
        const block: u8 = if (head.len > 0 and (head[0] == '|' or head[0] == '>')) head[0] else 0;
        if (block == 0) try value.appendSlice(a, head);
        // Indented continuation lines.
        while (i + 1 < line_buf.items.len) {
            const next = line_buf.items[i + 1];
            if (next.len > 0 and !isSpace(next[0])) break;
            i += 1;
            const piece = strip(next);
            if (block == '|') {
                if (value.items.len > 0) try value.append(a, '\n');
                try value.appendSlice(a, piece);
            } else if (piece.len == 0) {
                try value.append(a, '\n');
            } else {
                if (value.items.len > 0 and value.items[value.items.len - 1] != '\n') try value.append(a, ' ');
                try value.appendSlice(a, piece);
            }
        }
        var text = strip(value.items);
        if (block == 0 and text.len >= 2 and ((text[0] == '"' and text[text.len - 1] == '"') or (text[0] == '\'' and text[text.len - 1] == '\''))) {
            text = text[1 .. text.len - 1];
        } else if (block == 0) {
            // A plain scalar ends at " #" (a comment).
            if (std.mem.indexOf(u8, text, " #")) |h| text = strip(text[0..h]);
        }
        if (text.len == 0 or std.mem.eql(u8, text, "N/A") or std.mem.eql(u8, text, "null") or std.mem.eql(u8, text, "~")) continue;
        const owned = try a.dupe(u8, text);
        if (std.mem.eql(u8, key, "caption")) {
            if (std.ascii.eqlIgnoreCase(text, "n/a") or std.ascii.eqlIgnoreCase(text, "none") or std.ascii.eqlIgnoreCase(text, "null")) continue;
            out.caption = owned;
        } else if (std.mem.eql(u8, key, "bpm")) {
            out.bpm = owned;
        } else if (std.mem.eql(u8, key, "keyscale")) {
            out.keyscale = owned;
        } else if (std.mem.eql(u8, key, "timesignature")) {
            out.timesignature = owned;
        } else if (std.mem.eql(u8, key, "language")) {
            out.language = owned;
        } else if (std.mem.eql(u8, key, "duration")) {
            const d = std.fmt.parseFloat(f64, text) catch return error.BadPlanDuration;
            if (!std.math.isFinite(d)) return error.BadPlanDuration;
            out.duration = d;
        }
    }
    if (!seen_any) return error.BadPlanYaml;
    return out;
}

/// `format(value, ".15g")` for the values a duration takes.
pub fn formatSeconds(buf: []u8, value: f64) ![]const u8 {
    if (value == @trunc(value) and @abs(value) < 1e15) return std.fmt.bufPrint(buf, "{d}", .{@as(i64, @intFromFloat(value))});
    return std.fmt.bufPrint(buf, "{d}", .{value});
}

/// `replace_cot_field(plan, "duration", value)`: only the value changes, or the field is added before </think>.
pub fn replaceDuration(a: std.mem.Allocator, plan: []const u8, seconds: f64) ![]u8 {
    var buf: [64]u8 = undefined;
    const value = try formatSeconds(&buf, seconds);
    const fields = try planFields(a, plan);
    defer a.free(fields);
    for (fields) |f| if (std.mem.eql(u8, f.key, "duration")) {
        const line_end = std.mem.indexOfScalarPos(u8, plan, f.start, '\n') orelse plan.len;
        const line = plan[f.start..line_end];
        const colon = std.mem.indexOfScalar(u8, line, ':').?;
        var vs = f.start + colon + 1;
        while (vs < line_end and (plan[vs] == ' ' or plan[vs] == '\t')) vs += 1;
        var ve = line_end;
        while (ve > vs and isSpace(plan[ve - 1])) ve -= 1;
        return std.mem.concat(a, u8, &.{ plan[0..vs], value, plan[ve..] });
    };
    const end = std.mem.indexOf(u8, plan, "</think>") orelse return error.BadPlanYaml;
    const before = std.mem.trimEnd(u8, plan[0..end], " \t\r\n");
    return std.fmt.allocPrint(a, "{s}\nduration: {s}\n{s}", .{ before, value, plan[end..] });
}

/// The song's length as the plan settles it: the given duration as written, else the plan's own clamped to
/// [30, 600] (`automatic_code_generation_budget`), then at most `maximum`.
pub fn songSeconds(plan: Plan, given: bool, maximum: f64) !f64 {
    const written = plan.duration orelse return error.BadPlanDuration;
    const d = if (given) written else @max(@as(f64, MIN_AUTOMATIC_SECONDS), @min(written, @as(f64, MAX_DURATION_SECONDS)));
    return @min(d, maximum);
}

/// `code_generation_budget`: floor(seconds x 25), at least 2.
pub fn musicBudget(seconds: f64) !usize {
    if (!std.math.isFinite(seconds) or seconds <= 0 or seconds > MAX_DURATION_SECONDS) return error.BadDuration;
    const budget: usize = @intFromFloat(@floor(seconds * MUSIC_RATE_HZ));
    if (budget < 2) return error.BadDuration;
    return budget;
}

// ── DiT conditions ──

fn metaText(value: ?[]const u8) []const u8 {
    const v = strip(value orelse return "N/A");
    for ([_][]const u8{ "", "-1", "None", "none", "null", "N/A" }) |n| if (std.mem.eql(u8, v, n)) return "N/A";
    return v;
}

/// `dit_language`: "zxx" for lyrics with no words outside [tags], else the plan's first code, else `fallback`.
pub fn ditLanguage(planned: ?[]const u8, lyrics: []const u8, fallback: []const u8) []const u8 {
    var words = false;
    var depth: usize = 0;
    for (lyrics) |c| {
        if (c == '[') depth += 1 else if (c == ']' and depth > 0) depth -= 1 else if (depth == 0 and !isSpace(c)) words = true;
    }
    if (!words) return "zxx";
    if (planned) |p| {
        const comma = std.mem.indexOfScalar(u8, p, ',') orelse p.len;
        const first = strip(p[0..comma]);
        for ([_][]const u8{ "", "unknown", "und", "zxx", "None", "none", "null", "N/A" }) |n| if (std.mem.eql(u8, first, n)) return fallback;
        return first;
    }
    return fallback;
}

pub const Condition = struct { caption: []u8, lyrics: []u8 };

/// `format_condition`: the caption prompt with the metas and the lyric prompt with the language (caller frees both).
pub fn formatCondition(a: std.mem.Allocator, caption: []const u8, lyrics: []const u8, plan: Plan, seconds: f64, language: []const u8) !Condition {
    const ts = metaText(plan.timesignature);
    if (!std.mem.eql(u8, ts, "N/A")) {
        // .replace("time signature", "").strip()
        if (std.mem.indexOf(u8, ts, "time signature")) |_| {
            const replaced = try std.mem.replaceOwned(u8, a, ts, "time signature", "");
            defer a.free(replaced);
            const t = strip(replaced);
            return finish(a, caption, lyrics, plan, seconds, language, if (t.len == 0) "N/A" else t);
        }
    }
    return finish(a, caption, lyrics, plan, seconds, language, ts);
}

fn finish(a: std.mem.Allocator, caption: []const u8, lyrics: []const u8, plan: Plan, seconds: f64, language: []const u8, ts: []const u8) !Condition {
    const prompt = try std.fmt.allocPrint(a, "# Instruction\n{s}\n\n# Caption\n{s}\n\n# Metas\n- bpm: {s}\n- timesignature: {s}\n- keyscale: {s}\n- duration: {d} seconds\n<|endoftext|>\n", .{
        "Generate audio semantic tokens based on the given conditions:",
        caption,
        metaText(plan.bpm),
        ts,
        metaText(plan.keyscale),
        @as(i64, @intFromFloat(@ceil(seconds))),
    });
    errdefer a.free(prompt);
    const lyric = try std.fmt.allocPrint(a, "# Languages\n{s}\n\n# Lyric\n{s}<|endoftext|>\n", .{ language, lyrics });
    return .{ .caption = prompt, .lyrics = lyric };
}

// ── sampling ──

/// Draws one index from `logits` (changed in place): the window penalty over `history` (indices into `logits`),
/// softmax at the temperature in f32, the truncation rule, then the uniform `u` in [0, 1) walked over the kept
/// mass in id order. `scratch` holds `top_k` floats.
pub fn draw(logits: []f32, history: []const u32, cfg: Sampling, u_in: f64, scratch: []f32) u32 {
    // Window penalty: each listed token's logit divided (positive) or multiplied (negative) by penalty^count.
    if (cfg.penalty != 1.0 and cfg.window > 0) {
        const recent = history[history.len -| cfg.window..];
        for (recent, 0..) |t, i| {
            // Count once per distinct token (at its first occurrence in the window).
            if (std.mem.indexOfScalar(u32, recent[0..i], t) != null) continue;
            var count: f32 = 0;
            for (recent) |u| count += @floatFromInt(@intFromBool(u == t));
            const multiplier = std.math.pow(f32, cfg.penalty, count);
            const x = logits[t];
            logits[t] = if (x < 0) x * multiplier else x / multiplier;
        }
    }
    // softmax(logits * (1 / temperature)).
    const inv_t: f32 = 1.0 / cfg.temperature;
    var peak: f32 = -std.math.inf(f32);
    for (logits) |*x| {
        x.* *= inv_t;
        peak = @max(peak, x.*);
    }
    var total: f32 = 0;
    for (logits) |*x| {
        x.* = if (x.* == -std.math.inf(f32)) 0 else @exp(x.* - peak);
        total += x.*;
    }
    for (logits) |*x| x.* /= total;
    truncate(logits, cfg.top_p, cfg.top_k, scratch);
    var mass: f64 = 0;
    for (logits) |p| mass += p;
    var u = u_in * mass;
    var last_kept: u32 = 0;
    for (logits, 0..) |p, i| {
        if (p <= 0) continue;
        last_kept = @intCast(i);
        if (u < p) return @intCast(i);
        u -= p;
    }
    return last_kept;
}

/// `sampled_round.truncate`: top-k keeping exactly k (ties at the k-th value filled from the lowest ids), then top-p
/// measured on what top-k left (the token that crosses p included; ties at the last value again lowest ids first),
/// renormalized. Zeroes what is cut.
pub fn truncate(probs: []f32, top_p: f32, top_k: u32, scratch: []f32) void {
    const size = probs.len;
    const limited = top_k > 0 and top_k < size;
    if (top_p >= 1.0 and !limited) return;
    // The candidates in descending order.
    var ordered: []f32 = undefined;
    if (limited) {
        const k: usize = top_k;
        ordered = scratch[0..k];
        // A min-heap of the k largest.
        var n: usize = 0;
        for (probs) |p| {
            if (n < k) {
                ordered[n] = p;
                n += 1;
                var c = n - 1;
                while (c > 0) {
                    const parent = (c - 1) / 2;
                    if (ordered[parent] <= ordered[c]) break;
                    std.mem.swap(f32, &ordered[parent], &ordered[c]);
                    c = parent;
                }
            } else if (p > ordered[0]) {
                ordered[0] = p;
                var c: usize = 0;
                while (true) {
                    const l = 2 * c + 1;
                    if (l >= k) break;
                    const r = l + 1;
                    const m = if (r < k and ordered[r] < ordered[l]) r else l;
                    if (ordered[c] <= ordered[m]) break;
                    std.mem.swap(f32, &ordered[c], &ordered[m]);
                    c = m;
                }
            }
        }
        std.mem.sort(f32, ordered, {}, std.sort.desc(f32));
    } else {
        ordered = scratch[0..size];
        @memcpy(ordered, probs);
        std.mem.sort(f32, ordered, {}, std.sort.desc(f32));
    }
    var taken: usize = ordered.len;
    if (top_p < 1.0) {
        var sum: f32 = 0;
        for (ordered) |o| sum += o;
        const bound = top_p * sum;
        var before: f32 = 0;
        taken = 0;
        for (ordered) |o| {
            if (!(before < bound)) break;
            taken += 1;
            before += o;
        }
        if (taken == 0) taken = 1;
    }
    const cutoff = ordered[taken - 1];
    var above: usize = 0;
    var mass: f32 = 0;
    for (ordered[0..taken]) |o| {
        mass += o;
        if (o > cutoff) above += 1;
    }
    var budget = taken - above;
    if (mass <= 1e-12) mass = 1e-12;
    for (probs) |*p| {
        if (p.* > cutoff) {
            p.* /= mass;
        } else if (p.* == cutoff and budget > 0) {
            budget -= 1;
            p.* /= mass;
        } else p.* = 0;
    }
}

/// `draw` on the device, as MLX ops over logits [V] f32 nothing reads back: the same penalty, softmax, truncation
/// and id-order walk. The k-th value's ties keep their lowest ids through a running count of the tie, so no sort
/// over the vocabulary is needed. A pick is an [1] int32 on the device.
pub const GpuDraw = struct {
    a: std.mem.Allocator,
    s: mlx.mlx_stream,
    cfg: Sampling,
    v: c_int,
    /// The penalty window: the last `window` picks (int32), V where empty.
    hist: Array = .{ .ctx = null },
    /// 0, or -inf over the blocked ids (f32 [V]); null when none are.
    mask: Array = .{ .ctx = null },

    /// `history` seeds the penalty window; `blocked` [lo, hi) is never drawn.
    pub fn init(a: std.mem.Allocator, s: mlx.mlx_stream, v: usize, cfg: Sampling, history: []const u32, blocked: ?[2]u32) !GpuDraw {
        if (cfg.top_k == 0) return error.GpuDrawNeedsTopK;
        var d: GpuDraw = .{ .a = a, .s = s, .cfg = cfg, .v = @intCast(v) };
        errdefer d.deinit();
        var g = Graph.init(a, s);
        defer g.deinit();
        if (cfg.penalty != 1.0 and cfg.window > 0) {
            const w = try a.alloc(i32, cfg.window);
            defer a.free(w);
            @memset(w, d.v);
            const recent = history[history.len -| cfg.window..];
            for (recent, w[w.len - recent.len ..]) |h, *o| o.* = @intCast(h);
            d.hist = g.escape(try g.fromSlice(i32, w, &.{@intCast(w.len)}));
        }
        if (blocked) |b| {
            const m = try a.alloc(f32, v);
            defer a.free(m);
            for (m, 0..) |*x, i| x.* = if (i >= b[0] and i < b[1]) -std.math.inf(f32) else 0;
            d.mask = g.escape(try g.fromSlice(f32, m, &.{d.v}));
        }
        return d;
    }

    pub fn deinit(d: *GpuDraw) void {
        inline for (.{ &d.hist, &d.mask }) |x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(x.*);
            x.* = .{ .ctx = null };
        };
    }

    /// The pick from `logits` for the uniform `u` (caller frees); `previous`, the last pick, joins the window first.
    pub fn pick(d: *GpuDraw, logits: Array, previous: ?Array, u: f64) !Array {
        var g = Graph.init(d.a, d.s);
        defer g.deinit();
        if (d.hist.ctx != null) if (previous) |p| {
            const next = g.escape(try g.concat(&.{ try g.sliceAxis(d.hist, 0, 1, @intCast(d.cfg.window)), p }, 0));
            _ = mlx.mlx_array_free(d.hist);
            d.hist = next;
        };
        const w = try d.kept(&g, logits, if (d.hist.ctx != null) d.hist else null, true);
        return g.escape(try walk(&g, w, try g.scalar(@floatCast(@min(u, 1.0 - 1e-7)), .float32)));
    }

    /// The truncation's weights of logits rows x [.., V] f32, zero where cut: the blocked ids masked (`masked`), each
    /// windowed token's logit divided (positive) or multiplied (negative) by penalty^count once (`windows` [.., W]
    /// int32, V where empty), the temperature, then top-k and top-p with ties at the last value taken in id order.
    fn kept(d: *const GpuDraw, g: *Graph, logits: Array, windows: ?Array, masked: bool) !Array {
        const cfg = d.cfg;
        var x = logits;
        if (masked and d.mask.ctx != null) x = try g.add(x, d.mask);
        if (windows) |win| {
            const count = try penaltyCounts(g, win, d.v);
            const alpha = try g.call(mlx.mlx_power, .{ try g.scalar(cfg.penalty, .float32), count });
            x = try g.where(try g.less(x, try g.scalar(0, .float32)), try g.mul(x, alpha), try g.div(x, alpha));
        }
        if (cfg.temperature != 1.0) x = try g.mulScalar(x, 1.0 / cfg.temperature);
        const peak = try g.max(x, -1, true);
        const weight = try g.exp(try g.sub(x, peak));
        // The top-k values in descending order, and how many of them the nucleus takes.
        const k: c_int = @intCast(@min(cfg.top_k, @as(u32, @intCast(d.v))));
        const sorted = try sortedTop(g, x, k);
        var taken = try g.scalar(@floatFromInt(k), .float32);
        if (cfg.top_p < 1.0) {
            const w = try g.exp(try g.sub(sorted, peak));
            const before = try g.call(mlx.mlx_cumsum_axis, .{ w, -1, false, false, mlx.mlx_optional_dtype.none() });
            const bound = try g.mulScalar(try g.sum(w, -1, true), cfg.top_p);
            taken = try g.maximum(try g.sum(try g.astype(try g.less(before, bound), .float32), -1, true), try g.scalar(1, .float32));
        }
        // The kept set: above the last taken value, plus its ties in id order up to the count left.
        const axis = ops.shape(x).len - 1;
        const cut = if (cfg.top_p < 1.0)
            try g.takeAlong(sorted, try g.astype(try g.sub(taken, try g.scalar(1, .float32)), .int32), -1)
        else
            try g.sliceAxis(sorted, axis, k - 1, k);
        const above = try g.greater(x, cut);
        const tie = try g.equal(x, cut);
        const left = try g.sub(taken, try g.sum(try g.astype(above, .float32), -1, true));
        const rank = try g.call(mlx.mlx_cumsum_axis, .{ try g.astype(tie, .float32), -1, false, true, mlx.mlx_optional_dtype.none() });
        const keep = try g.call(mlx.mlx_logical_or, .{ above, try g.call(mlx.mlx_logical_and, .{ tie, try g.call(mlx.mlx_less_equal, .{ rank, left }) }) });
        return g.where(keep, weight, try g.scalar(0, .float32));
    }
};

// Metal implements partition as a full sort. A value outside its block's top k
// cannot raise the global cutoff. Ties are still resolved on the original ids.
fn sortedTop(g: *Graph, x: Array, k: c_int) !Array {
    const axis = ops.shape(x).len - 1;
    const v = ops.shape(x)[axis];
    const block = 2048;
    var candidates = x;
    if (v > block and k < block) {
        const end = v - @rem(v, block);
        const blocks = try g.reshape(try g.sliceAxis(x, axis, 0, end), &.{ -1, block });
        const top = try g.call(mlx.mlx_topk_axis, .{ blocks, k, -1 });
        const dims = [_]c_int{ -1, @divExact(end, block) * k };
        candidates = try g.reshape(top, dims[1 - axis ..]);
        if (end < v) candidates = try g.concat(&.{ candidates, try g.sliceAxis(x, axis, end, v) }, -1);
    }
    const sorted = try g.call(mlx.mlx_sort_axis, .{ try g.neg(candidates), -1 });
    return g.neg(try g.sliceAxis(sorted, axis, 0, k));
}

fn penaltyCounts(g: *Graph, win: Array, v: c_int) !Array {
    // The extra bin absorbs empty history slots without touching a real code.
    const sh = ops.shape(win);
    const dims = [_]c_int{ sh[0], v + 1 };
    const bins = try g.zeros(dims[2 - sh.len ..], .float32);
    const counts = try g.call(mlx.mlx_scatter_add_axis, .{ bins, win, try g.ones(sh, .float32), -1 });
    return g.sliceAxis(counts, sh.len - 1, 0, v);
}

/// The index each row of weights w [.., V] draws for its uniform u ([.., 1] or a scalar): the first whose running
/// mass in id order passes u times the row's mass, as [.., 1] int32.
fn walk(g: *Graph, w: Array, u: Array) !Array {
    const axis = ops.shape(w).len - 1;
    const v = ops.shape(w)[axis];
    const mass = try g.call(mlx.mlx_cumsum_axis, .{ w, -1, false, true, mlx.mlx_optional_dtype.none() });
    const r = try g.mul(try g.sliceAxis(mass, axis, v - 1, v), u);
    return g.astype(try g.argmax(try g.astype(try g.greater(mass, r), .float32), -1, true), .int32);
}

// ── the driver ──

const lm_mod = @import("lm.zig");
const drafter_mod = @import("drafter.zig");
const log = @import("../../sdk/util/log.zig");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const Graph = ops.Graph;
const Array = ops.Array;

/// What the request gives the stages (strings borrowed).
pub const Request = struct {
    caption: []const u8,
    lyrics: []const u8,
    seed: u64,
    duration: ?f64 = null,
    bpm: ?u32 = null,
    keyscale: ?[]const u8 = null,
    timesignature: ?[]const u8 = null,
    /// The DiT's lyric language when the plan names none (the reference asks py3langid).
    vocal_language: []const u8 = "en",
    /// Plan an intermediate ABC score before music codes (implied when `score` is provided).
    use_abc: bool = false,
    /// Validated ABC score prefix (cover, from `validateScore`): replaces the ABC stage while keeping plan + music stages.
    score: ?[]const u8 = null,
};

/// Called once per generated token with the stage's name; an error stops the stage.
pub const Tick = struct {
    ctx: ?*anyopaque = null,
    step: ?*const fn (ctx: ?*anyopaque, stage: []const u8, done: u32, total: u32) anyerror!void = null,

    fn at(t: Tick, stage: []const u8, done: usize, total: usize) !void {
        if (t.step) |f| try f(t.ctx, stage, @intCast(done), @intCast(total));
    }
};

/// The LM's result: the 25 Hz codes, optional ABC score, and the DiT's two condition texts (owned by the caller).
pub const Song = struct {
    codes: []u32,
    caption: []u8,
    lyrics: []u8,
    abc: ?[]u8 = null,
    seconds: f64,
    /// Plan tokens drawn (every try) and the plan stage's wall time.
    plan_tokens: usize = 0,
    plan_ns: u64 = 0,
    /// ABC score tokens drawn and the ABC stage's wall time (0 when not planned).
    abc_tokens: usize = 0,
    abc_ns: u64 = 0,

    pub fn deinit(s: *Song, a: std.mem.Allocator) void {
        a.free(s.codes);
        a.free(s.caption);
        a.free(s.lyrics);
        if (s.abc) |t| a.free(t);
    }
};

const Stop = enum { token, text, limit };

/// Checks whether the decoded suffix of `ids` contains `needle` (bounded to the last 8 tokens).
fn endsWithStopText(m: *const lm_mod.Lm, a: std.mem.Allocator, ids: []const u32, needle: []const u8) !bool {
    if (ids.len == 0 or needle.len == 0) return false;
    // Skip decoding when the latest token cannot end `needle`.
    if (m.tok.id_to_token.get(ids[ids.len - 1])) |piece| {
        if (std.mem.indexOfScalar(u8, piece, needle[needle.len - 1]) == null) return false;
    }
    const tail = ids[ids.len -| 8..];
    const s = try m.tok.decode(a, tail, false);
    defer a.free(s);
    return std.mem.indexOf(u8, s, needle) != null;
}

/// Samples after `prefix ++ ids` until a stop token or `limit` tokens in `ids` (stops appended only when `keep_stop`
/// says so). On the full head the music range is blocked; on the music head `ids` hold vocabulary ids and the
/// penalty history is in head-index space.
fn sample(
    m: *const lm_mod.Lm,
    a: std.mem.Allocator,
    prefix: []const u32,
    ids: *std.ArrayList(u32),
    head: lm_mod.Head,
    cfg: Sampling,
    limit: usize,
    seed: u64,
    keep_stop: *const fn (m: *const lm_mod.Lm, id: u32) bool,
    stop_think: bool,
    stop_text: ?[]const u8,
    stage: []const u8,
    tick: Tick,
) !Stop {
    if (mlx.streamIsGpu(m.s) and cfg.top_k > 0 and !m.host_sampling) {
        if (m.drafter) |dr| return sampleDrafted(m, dr, a, prefix, ids, head, cfg, limit, seed, keep_stop, stop_think, stop_text, stage, tick);
        return samplePipelined(m, a, prefix, ids, head, cfg, limit, seed, keep_stop, stop_think, stop_text, stage, tick);
    }
    var sess = try m.session(prefix.len + @max(limit, ids.items.len) + 1);
    defer sess.deinit();
    const start = try a.alloc(u32, prefix.len + ids.items.len);
    defer a.free(start);
    @memcpy(start[0..prefix.len], prefix);
    @memcpy(start[prefix.len..], ids.items);
    var prng = std.Random.DefaultPrng.init(seed);
    const scratch = try a.alloc(f32, if (cfg.top_k > 0) cfg.top_k else m.vocab);
    defer a.free(scratch);
    var history: std.ArrayList(u32) = .empty;
    defer history.deinit(a);
    var logits = try m.feed(&sess, start, head);
    defer m.a.free(logits);
    while (ids.items.len < limit) {
        if (head == .full) {
            const lo: usize = m.first_music;
            @memset(logits[lo..@min(logits.len, lo + m.music_tokens)], -std.math.inf(f32));
        }
        const pick = draw(logits, history.items, cfg, prng.random().float(f64), scratch);
        const id: u32 = if (head == .music) m.music_ids[pick] else pick;
        if (m.isStop(id) or (stop_think and head == .full and id == m.think_end)) {
            if (keep_stop(m, id)) try ids.append(a, id);
            return .token;
        }
        try ids.append(a, id);
        try history.append(a, pick);
        try tick.at(stage, ids.items.len, limit);
        if (stop_text) |needle| if (try endsWithStopText(m, a, ids.items, needle)) return .text;
        if (ids.items.len >= limit) break;
        const next = try m.feed(&sess, &.{id}, head);
        m.a.free(logits);
        logits = next;
    }
    return .limit;
}

/// `sample` on the device: each pick stays there and feeds the next step, which is queued before the pick is read,
/// so the host builds step n+1 while the GPU runs step n. A stop read at n leaves step n+1 unused; the session
/// ends with the stage.
fn samplePipelined(
    m: *const lm_mod.Lm,
    a: std.mem.Allocator,
    prefix: []const u32,
    ids: *std.ArrayList(u32),
    head: lm_mod.Head,
    cfg: Sampling,
    limit: usize,
    seed: u64,
    keep_stop: *const fn (m: *const lm_mod.Lm, id: u32) bool,
    stop_think: bool,
    stop_text: ?[]const u8,
    stage: []const u8,
    tick: Tick,
) !Stop {
    var sess = try m.session(prefix.len + @max(limit, ids.items.len) + 1);
    defer sess.deinit();
    const start = try a.alloc(u32, prefix.len + ids.items.len);
    defer a.free(start);
    @memcpy(start[0..prefix.len], prefix);
    @memcpy(start[prefix.len..], ids.items);
    var prng = std.Random.DefaultPrng.init(seed);
    const rows: usize = if (head == .music) m.music_ids.len else m.vocab;
    const blocked: ?[2]u32 = if (head == .full) .{ m.first_music, m.first_music + m.music_tokens } else null;
    var d = try GpuDraw.init(a, m.s, rows, cfg, &.{}, blocked);
    defer d.deinit();
    var current: Array = blk: {
        const logits = try m.feedLazy(&sess, start, head);
        defer _ = mlx.mlx_array_free(logits);
        break :blk try d.pick(logits, null, prng.random().float(f64));
    };
    defer _ = mlx.mlx_array_free(current);
    try sess.evalWith(&.{current}, null, true);
    while (ids.items.len < limit) {
        // Queue the next step on this pick before reading it.
        var next: Array = .{ .ctx = null };
        errdefer if (next.ctx != null) {
            _ = mlx.mlx_array_free(next);
        };
        if (ids.items.len + 1 < limit) {
            const token = try m.tokenOf(current, head);
            defer _ = mlx.mlx_array_free(token);
            const logits = (try m.step(&sess, token, head)).?;
            defer _ = mlx.mlx_array_free(logits);
            next = try d.pick(logits, current, prng.random().float(f64));
            try sess.evalWith(&.{next}, null, true);
        }
        try mlx.check(mlx.mlx_array_eval(current));
        const pick: u32 = @intCast((mlx.mlx_array_data_int32(current) orelse return error.NoData)[0]);
        _ = mlx.mlx_array_free(current);
        current = next;
        next = .{ .ctx = null };
        const id: u32 = if (head == .music) m.music_ids[pick] else pick;
        if (m.isStop(id) or (stop_think and head == .full and id == m.think_end)) {
            if (keep_stop(m, id)) try ids.append(a, id);
            return .token;
        }
        try ids.append(a, id);
        try tick.at(stage, ids.items.len, limit);
        if (stop_text) |needle| if (try endsWithStopText(m, a, ids.items, needle)) return .text;
    }
    return .limit;
}

/// `sample` with the drafter (mlx-dspark's sampled round with `sampled_round.py`'s additions): each round draws
/// `cap` tokens row by row from the drafter's distributions q (the Markov bias of the token before, the same window
/// penalty and truncation, but no blocked ids), runs them through the LM in one forward, and accepts each with
/// probability min(1, p / q) against the LM's distribution p; the first rejected row is drawn from max(0, p - q),
/// a round that accepts every draft draws a bonus from p. The tokens follow p whatever q is. One read-back a round.
fn sampleDrafted(
    m: *const lm_mod.Lm,
    dr: *const drafter_mod.Drafter,
    a: std.mem.Allocator,
    prefix: []const u32,
    ids: *std.ArrayList(u32),
    head: lm_mod.Head,
    cfg: Sampling,
    limit: usize,
    seed: u64,
    keep_stop: *const fn (m: *const lm_mod.Lm, id: u32) bool,
    stop_think: bool,
    stop_text: ?[]const u8,
    stage: []const u8,
    tick: Tick,
) !Stop {
    const cap: c_int = if (head == .music) lm_mod.DRAFT_MUSIC else lm_mod.DRAFT_PLAN;
    var sess = try m.session(prefix.len + @max(limit, ids.items.len) + @as(usize, @intCast(cap)) + 2);
    defer sess.deinit();
    var ctx = try dr.context(@intCast(sess.cap));
    defer ctx.deinit();
    const start = try a.alloc(u32, prefix.len + ids.items.len);
    defer a.free(start);
    @memcpy(start[0..prefix.len], prefix);
    @memcpy(start[prefix.len..], ids.items);
    var prng = std.Random.DefaultPrng.init(seed);
    const rows: usize = if (head == .music) m.music_ids.len else m.vocab;
    const blocked: ?[2]u32 = if (head == .full) .{ m.first_music, m.first_music + m.music_tokens } else null;
    var d = try GpuDraw.init(a, m.s, rows, cfg, &.{}, blocked);
    defer d.deinit();
    var history: std.ArrayList(i32) = .empty;
    defer history.deinit(a);
    var rounds: usize = 0;
    var accepted: usize = 0;
    defer if (rounds > 0) log.info("[acemusic] drafter accept={d:.2} {s}: {d} drafts a round, {d} rounds\n", .{
        @as(f64, @floatFromInt(accepted)) / @as(f64, @floatFromInt(rounds)), stage, cap, rounds,
    });
    var picks: [16]u32 = undefined;
    var n_picks: usize = 1;
    picks[0] = blk: {
        const logits = try prefillTapped(m, dr, &sess, &ctx, start, head);
        defer _ = mlx.mlx_array_free(logits);
        const p = try d.pick(logits, null, prng.random().float(f64));
        defer _ = mlx.mlx_array_free(p);
        try sess.evalWith(&.{p}, &ctx, false);
        break :blk @intCast((mlx.mlx_array_data_int32(p) orelse return error.NoData)[0]);
    };
    while (true) {
        for (picks[0..n_picks]) |pick| {
            const id: u32 = if (head == .music) m.music_ids[pick] else pick;
            if (m.isStop(id) or (stop_think and head == .full and id == m.think_end)) {
                if (keep_stop(m, id)) try ids.append(a, id);
                return .token;
            }
            try ids.append(a, id);
            try history.append(a, @intCast(pick));
            try tick.at(stage, ids.items.len, limit);
            if (stop_text) |needle| if (try endsWithStopText(m, a, ids.items, needle)) return .text;
            if (ids.items.len >= limit) return .limit;
        }
        const n = try draftRound(m, dr, &d, &sess, &ctx, ids.items[ids.items.len - 1], history.items, cap, head, prng.random(), &picks);
        rounds += 1;
        accepted += n - 1;
        n_picks = n;
    }
}

/// The prompt through the LM in chunks, each chunk's taps into the drafter's context: the last row's logits [V].
fn prefillTapped(m: *const lm_mod.Lm, dr: *const drafter_mod.Drafter, sess: *lm_mod.Lm.Session, ctx: *drafter_mod.Drafter.Context, ids: []const u32, head: lm_mod.Head) !Array {
    var start: usize = 0;
    while (true) {
        const end = @min(ids.len, start + lm_mod.PREFILL_CHUNK);
        const last = end == ids.len;
        var g = Graph.init(m.a, m.s);
        defer g.deinit();
        const index = try g.fromSlice(u32, ids[start..end], &.{@intCast(end - start)});
        const r = try m.forward(sess, index, if (last) head else null, .{ .taps = &dr.taps });
        errdefer if (r.logits) |l| {
            _ = mlx.mlx_array_free(l);
        };
        try dr.extend(ctx, try g.adopt(r.taps.?));
        if (last) return r.logits.?;
        try sess.evalWith(&.{}, ctx, false);
        start = end;
    }
}

/// One round after the committed token `pending`: fills `out` with the accepted drafts' head indices and the drawn
/// one, returns how many.
fn draftRound(
    m: *const lm_mod.Lm,
    dr: *const drafter_mod.Drafter,
    d: *const GpuDraw,
    sess: *lm_mod.Lm.Session,
    ctx: *drafter_mod.Drafter.Context,
    pending: u32,
    history: []const i32,
    cap: c_int,
    head: lm_mod.Head,
    rng: std.Random,
    out: *[16]u32,
) !usize {
    var g = Graph.init(m.a, m.s);
    defer g.deinit();
    const n_cap: usize = @intCast(cap);
    const music = head == .music;
    // The uniforms in a fixed order: the drafts, the accept tests, the last draw.
    var u_draft: [16]f32 = undefined;
    var u_accept: [16]f32 = undefined;
    for (u_draft[0..n_cap]) |*u| u.* = @floatCast(@min(rng.float(f64), 1.0 - 1e-7));
    for (u_accept[0..n_cap]) |*u| u.* = @floatCast(rng.float(f64));
    const u_last: f32 = @floatCast(@min(rng.float(f64), 1.0 - 1e-7));
    // Row i's penalty window: the last `window` of the history and the first i drafts, V where empty.
    var window: ?Array = null;
    const width: c_int = @intCast(d.cfg.window);
    if (d.hist.ctx != null) {
        var buf: [256]i32 = undefined;
        if (d.cfg.window > buf.len) return error.WindowTooWide;
        const w = buf[0..d.cfg.window];
        @memset(w, d.v);
        const recent = history[history.len -| w.len..];
        @memcpy(w[w.len - recent.len ..], recent);
        window = try g.fromSlice(i32, w, &.{width});
    }
    var windows: [17]Array = undefined;
    var qs: [16]Array = undefined;
    var drawn: [16]Array = undefined;
    var tokens: [17]Array = undefined;
    tokens[0] = try g.fromSlice(u32, &.{pending}, &.{1});
    const base = try g.adopt(try dr.propose(ctx, tokens[0], cap, music));
    // Run the drafter while the host builds the sampling and verification graphs.
    try ops.asyncMany(&.{base});
    for (0..n_cap) |i| {
        if (window) |w| windows[i] = try g.expandDims(w, 0);
        const row = try g.reshape(try g.sliceAxis(base, 0, @intCast(i), @intCast(i + 1)), &.{-1});
        const w = try d.kept(&g, try g.add(row, try dr.markov(&g, tokens[i], music)), window, false);
        drawn[i] = try walk(&g, w, try g.scalar(u_draft[i], .float32));
        qs[i] = try g.expandDims(try g.div(w, try g.sum(w, -1, true)), 0);
        tokens[i + 1] = try g.astype(try g.adopt(try m.tokenOf(drawn[i], head)), .uint32);
        if (window) |w0| window = try g.concat(&.{ try g.sliceAxis(w0, 0, 1, width), drawn[i] }, 0);
    }
    if (window) |w| windows[n_cap] = try g.expandDims(w, 0);
    const r = try m.forward(sess, try g.concat(tokens[0 .. n_cap + 1], 0), head, .{ .all_rows = true, .taps = &dr.taps, .capture = true });
    const logits = try g.adopt(r.logits.?);
    const taps = try g.adopt(r.taps.?);
    const pw = try d.kept(&g, logits, if (window != null) try g.concat(windows[0 .. n_cap + 1], 0) else null, true);
    const p = try g.div(pw, try g.sum(pw, -1, true));
    const q = try g.concat(&.{ try g.concat(qs[0..n_cap], 0), try g.zeros(&.{ 1, d.v }, .float32) }, 0);
    const choice = try g.concat(drawn[0..n_cap], 0);
    const at = try g.expandDims(choice, 1);
    const pd = try g.takeAlong(try g.sliceAxis(p, 0, 0, cap), at, 1);
    const qd = try g.takeAlong(try g.sliceAxis(q, 0, 0, cap), at, 1);
    const ratio = try g.minimum(try g.div(pd, try g.maximum(qd, try g.scalar(1e-9, .float32))), try g.scalar(1, .float32));
    // The accepted prefix: the rows before the first failed test.
    const failed = try g.astype(try g.call(mlx.mlx_greater_equal, .{ try g.fromSlice(f32, u_accept[0..n_cap], &.{ cap, 1 }), ratio }), .float32);
    const before = try g.call(mlx.mlx_cumsum_axis, .{ failed, 0, false, true, mlx.mlx_optional_dtype.none() });
    const n_arr = try g.astype(try g.sum(try g.astype(try g.equal(before, try g.scalar(0, .float32)), .int32), 0, false), .int32);
    // Row n's residual, or the bonus from p when every draft passed (q's row there is zero).
    const resid = try g.maximum(try g.sub(try g.take(p, n_arr, 0), try g.take(q, n_arr, 0)), try g.scalar(0, .float32));
    const last = try walk(&g, resid, try g.scalar(u_last, .float32));
    try sess.evalWith(&.{ n_arr, last, choice }, ctx, false);
    const n: usize = @intCast((mlx.mlx_array_data_int32(n_arr) orelse return error.NoData)[0]);
    const chosen = mlx.mlx_array_data_int32(choice) orelse return error.NoData;
    for (out[0..n], chosen[0..n]) |*o, c| o.* = @intCast(c);
    out[n] = @intCast((mlx.mlx_array_data_int32(last) orelse return error.NoData)[0]);
    try sess.commit(cap + 1, @intCast(n + 1));
    try dr.extend(ctx, try g.sliceAxis(taps, 1, 0, @intCast(n + 1)));
    return n + 1;
}

fn keepThinkEnd(m: *const lm_mod.Lm, id: u32) bool {
    return id == m.think_end;
}

fn keepNone(m: *const lm_mod.Lm, id: u32) bool {
    _ = .{ m, id };
    return false;
}

/// Caps the music token budget to what fits in `lm.CONTEXT` after `prefix_len` and draft headroom.
fn musicLimit(duration: ?f64, prefix_len: usize) !usize {
    const headroom: usize = @intCast(lm_mod.DRAFT_MUSIC + 2);
    const room = @as(usize, @intCast(lm_mod.CONTEXT)) -| (prefix_len + headroom);
    if (room < 2) return error.ContextFull;
    return @min(try musicBudget(duration orelse MAX_DURATION_SECONDS), room);
}

const AbcStageResult = struct {
    abc_out: ?[]u8,
    music_text: []const u8,
};

/// Resolves a model-generated ABC stage into the output score and the music stage's prompt text:
/// closed `</abc>`, barline-recovered prefix, or fallback to `use_abc: false`.
fn finalizeAbc(a: std.mem.Allocator, arena: std.mem.Allocator, abc_stop: Stop, raw_in: []const u8, chat: []const u8, user: []const u8, plan_text: []const u8) !AbcStageResult {
    var raw = raw_in;
    if (abc_stop == .text) {
        if (std.mem.indexOf(u8, raw, "</abc>")) |at| raw = raw[0 .. at + "</abc>".len];
    }
    if (abc_stop == .text and std.mem.endsWith(u8, raw, "</abc>")) {
        const body = raw[0 .. raw.len - "</abc>".len];
        const abc_out = try a.dupe(u8, body);
        errdefer a.free(abc_out);
        return .{
            .abc_out = abc_out,
            .music_text = try std.mem.concat(arena, u8, &.{ chat, plan_text, "\n<abc>\n", raw, "\n\n" }),
        };
    }
    const complete = completedAbcPrefix(raw);
    if (complete.len > 0) {
        const abc_out = try std.mem.concat(a, u8, &.{ complete, "\n" });
        errdefer a.free(abc_out);
        return .{
            .abc_out = abc_out,
            .music_text = try std.mem.concat(arena, u8, &.{ chat, plan_text, "\n<abc>\n", complete, "\n</abc>\n\n" }),
        };
    }
    const without_abc = try chatPrompt(arena, user, false);
    return .{
        .abc_out = null,
        .music_text = try std.mem.concat(arena, u8, &.{ without_abc, plan_text, "\n\n" }),
    };
}

/// The plan, optional ABC score (planned or given for a cover), and music stages (`lm/stages.py`).
pub fn compose(m: *const lm_mod.Lm, a: std.mem.Allocator, req: Request, tick: Tick) !Song {
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();
    const t0 = std.Io.Timestamp.now(io, .awake).toNanoseconds();

    var given_score: ?[]const u8 = null;
    var score_meta: ScoreMeta = .{};
    if (req.score) |score| {
        if (score.len > 0) {
            const score_ids = try m.tok.encode(arena, score);
            if (score_ids.len > ABC_LIMIT) return error.ScoreTooLong;
            given_score = score;
            score_meta = try scoreMetas(arena, score);
        }
    }
    const use_abc = req.use_abc or given_score != null;

    const user = try userPrompt(arena, req.caption, req.lyrics);
    const chat = try chatPrompt(arena, user, use_abc);
    const prefix = try m.tok.encode(arena, chat);

    // Explicit request fields win over a cover score's header defaults.
    var given: Given = .{
        .keyscale = req.keyscale orelse score_meta.keyscale,
        .timesignature = req.timesignature orelse score_meta.timesignature,
        .bpm = score_meta.bpm,
    };
    if (req.bpm) |b| given.bpm = try std.fmt.allocPrint(arena, "{d}", .{b});
    if (req.duration) |d| {
        const buf = try arena.alloc(u8, 64);
        given.duration = try formatSeconds(buf, @min(d, @as(f64, MAX_DURATION_SECONDS)));
    }

    // The plan: drawn again (own seed) when it does not close or parse; cut and continued where a given field departs.
    var plan_text: []const u8 = undefined;
    var plan: Plan = undefined;
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(a);
    var attempt: u64 = 0;
    var forced: usize = 0;
    var reset = true;
    var plan_tokens: usize = 0;
    drafting: while (true) {
        if (attempt >= PLAN_TRIES) return error.NoPlan;
        if (reset) {
            ids.clearRetainingCapacity();
            if (given.bpm) |b| {
                const head = try std.fmt.allocPrint(arena, "<think>\nbpm: {s}\n", .{b});
                try ids.appendSlice(a, try m.tok.encode(arena, head));
            }
            forced = 0;
            reset = false;
        }
        const seed = req.seed +% attempt *% RETRY_SEED_STRIDE +% forced;
        const before = ids.items.len;
        const stop = try sample(m, a, prefix, &ids, .full, Sampling.plan, PLAN_LIMIT, seed, &keepThinkEnd, true, null, "plan", tick);
        plan_tokens += ids.items.len -| before;
        const text = try m.tok.decode(arena, ids.items, false);
        const closed = if (stop == .token) extractPlan(text) else null;
        if (closed == null) {
            attempt += 1;
            reset = true;
            continue :drafting;
        }
        if (try givenPlanPrefix(arena, closed.?, given)) |cut| {
            forced += 1;
            if (forced > MAX_FORCED) {
                attempt += 1;
                reset = true;
                continue :drafting;
            }
            ids.clearRetainingCapacity();
            try ids.appendSlice(a, try m.tok.encode(arena, cut));
            continue :drafting;
        }
        plan = parsePlan(arena, closed.?) catch {
            attempt += 1;
            reset = true;
            continue :drafting;
        };
        const settled = songSeconds(plan, req.duration != null, MAX_DURATION_SECONDS) catch {
            attempt += 1;
            reset = true;
            continue :drafting;
        };
        plan_text = closed.?;
        if (plan.duration.? != settled) {
            plan_text = try replaceDuration(arena, plan_text, settled);
            plan.duration = settled;
        }
        break;
    }
    const seconds = plan.duration.?;
    const plan_ns: u64 = @intCast(std.Io.Timestamp.now(io, .awake).toNanoseconds() - t0);

    // Optional Stage 2 (ABC score): given score stands in place of model-written score;
    // an unclosed generated score recovers through the last barline, or falls back to `use_abc: false`.
    var abc_out: ?[]u8 = null;
    errdefer if (abc_out) |t| a.free(t);
    var abc_tokens: usize = 0;
    var abc_ns: u64 = 0;
    var music_text: []const u8 = undefined;
    if (given_score) |score| {
        abc_out = try std.mem.concat(a, u8, &.{ score, "\n" });
        music_text = try std.mem.concat(arena, u8, &.{ chat, plan_text, "\n<abc>\n", score, "\n</abc>\n\n" });
    } else if (use_abc) {
        const t_abc0 = std.Io.Timestamp.now(io, .awake).toNanoseconds();
        const abc_prefix = try m.tok.encode(arena, try std.mem.concat(arena, u8, &.{ chat, plan_text, "\n<abc>\n" }));
        ids.clearRetainingCapacity();
        const abc_stop = try sample(m, a, abc_prefix, &ids, .full, Sampling.abc, ABC_LIMIT, req.seed, &keepNone, false, "</abc>", "abc", tick);
        abc_tokens = ids.items.len;
        const raw = try m.tok.decode(arena, ids.items, false);
        const done = try finalizeAbc(a, arena, abc_stop, raw, chat, user, plan_text);
        abc_out = done.abc_out;
        music_text = done.music_text;
        abc_ns = @intCast(std.Io.Timestamp.now(io, .awake).toNanoseconds() - t_abc0);
    } else {
        music_text = try std.mem.concat(arena, u8, &.{ chat, plan_text, "\n\n" });
    }

    // The music: 25 codes a second on the music head, bounded by the request's duration and remaining LM context.
    const music_prefix = try m.tok.encode(arena, music_text);
    const limit = try musicLimit(req.duration, music_prefix.len);
    ids.clearRetainingCapacity();
    _ = try sample(m, a, music_prefix, &ids, .music, Sampling.music, limit, req.seed +% 1, &keepNone, false, null, "music", tick);
    if (ids.items.len == 0) return error.NoMusic;
    const codes = try a.alloc(u32, ids.items.len);
    errdefer a.free(codes);
    for (ids.items, codes) |id, *c| c.* = id - m.first_music;

    const language = ditLanguage(plan.language, req.lyrics, req.vocal_language);
    const cond = try formatCondition(a, plan.caption orelse strip(req.caption), req.lyrics, plan, seconds, language);
    return .{
        .codes = codes,
        .caption = cond.caption,
        .lyrics = cond.lyrics,
        .abc = abc_out,
        .seconds = seconds,
        .plan_tokens = plan_tokens,
        .plan_ns = plan_ns,
        .abc_tokens = abc_tokens,
        .abc_ns = abc_ns,
    };
}

// ── tests ──

const testing = std.testing;
const oracle = @import("oracle.zig");

test "acemusic stages: the prompt is the reference's, bytes for bytes" {
    const a = testing.allocator;
    const user = try userPrompt(a, "  dreamy synthwave ", "[Verse]\r\n  neon lights  \r\n\r\n[Chorus]\nhold on\n");
    defer a.free(user);
    try testing.expectEqualStrings("# Caption\ndreamy synthwave\n\n# Lyric\n[Verse]\nneon lights\n\n[Chorus]\nhold on\n", user);
    const inst = try userPrompt(a, "piano", "[Intro]\n[00:12][Outro]\n[ * ]\n");
    defer a.free(inst);
    try testing.expectEqualStrings("# Caption\npiano\n\n# Lyric\n[Instrumental]\n", inst);
    try testing.expectError(error.EmptyCaption, userPrompt(a, "  ", "x"));
    const chat = try chatPrompt(a, inst, false);
    defer a.free(chat);
    try testing.expectEqualStrings("<|im_start|>system\n# Instruction\nGenerate audio semantic tokens based on the given conditions:<|im_end|>\n" ++
        "<|im_start|>user\n# Caption\npiano\n\n# Lyric\n[Instrumental]\n\n\n# Reference\nnone\nuse_abc: false<|im_end|>\n<|im_start|>assistant\n", chat);
    const chat_abc = try chatPrompt(a, inst, true);
    defer a.free(chat_abc);
    try testing.expect(std.mem.indexOf(u8, chat_abc, "use_abc: true<|im_end|>") != null);
}

test "acemusic stages: completedAbcPrefix and scoreMetas match reference rules" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const score =
        \\X:1
        \\T:
        \\M:4/4
        \\L:1/16
        \\Q:1/4=120
        \\V: Vocal clef=treble name="Vocal Melody" snm="Vocal"
        \\K:Bb
        \\% verse | ignored
        \\V: Vocal
        \\"Bb|C"B2c2c2c2c4E2F2-|"Eb"F2d4d6z4|
        \\V: Ins
        \\Z|z12z2d2|trailing
    ;
    const complete = completedAbcPrefix(score);
    try testing.expect(std.mem.endsWith(u8, complete, "z2d2|"));
    try testing.expectEqualStrings("X:1\nM:4/4\nK:C\nC4D4E4F4|", completedAbcPrefix("X:1\nM:4/4\nK:C\nC4D4E4F4|"));
    try testing.expectEqualStrings("", completedAbcPrefix("X:1\nT:\n"));
    try testing.expectEqualStrings("", completedAbcPrefix("K:C\n% comment |\n\"C|G\"\n"));

    try testing.expectEqualStrings("X:1\nM:4/4\nK:C\nC4D4E4F4|", validateScore("  X:1\nM:4/4\nK:C\nC4D4E4F4|trailing ").ok);
    try testing.expectEqualStrings("'abc' needs a K: header and at least one complete bar", validateScore("X:1\nT:\n").err);
    try testing.expectEqualStrings("'abc' must not contain '</abc>'", validateScore("X:1\nK:C\nC4|</abc>\nD4|").err);
    try testing.expectEqualStrings("'abc' must not contain '<|im_end|>'", validateScore("X:1\nK:C\nC4|<|im_end|>\nD4|").err);

    const m1 = try scoreMetas(a, complete);
    try testing.expectEqualStrings("B♭ major", m1.keyscale.?);
    try testing.expectEqualStrings("4", m1.timesignature.?);
    try testing.expectEqualStrings("120", m1.bpm.?);

    const m2 = try scoreMetas(a, "M:6/8\nQ:3/8=60\nK:F#m\n");
    try testing.expectEqualStrings("F# minor", m2.keyscale.?);
    try testing.expectEqualStrings("6", m2.timesignature.?);
    try testing.expectEqualStrings("90", m2.bpm.?);

    const m3 = try scoreMetas(a, "K:Ddor\nQ:0/4=120\n");
    try testing.expect(m3.keyscale == null and m3.timesignature == null and m3.bpm == null);
    const m4 = try scoreMetas(a, "Q:10/1=1e308\n");
    try testing.expect(m4.bpm == null);
    const m5 = try scoreMetas(a, "Q:1/1000000=1e-320\n");
    try testing.expect(m5.bpm == null);

    // musicLimit clamps auto-duration to remaining LM context so long ABC scores never hit ContextFull.
    try testing.expectEqual(@as(usize, @intCast(lm_mod.CONTEXT)) - 10000 - @as(usize, @intCast(lm_mod.DRAFT_MUSIC + 2)), try musicLimit(null, 10000));
    try testing.expectEqual(@as(usize, 1500), try musicLimit(60, 10000));
    try testing.expectError(error.ContextFull, musicLimit(null, @intCast(lm_mod.CONTEXT)));

    // finalizeAbc covers closed </abc>, unclosed barline recovery, and fallback to use_abc: false.
    const user = try userPrompt(a, "jazz", "");
    const chat = try chatPrompt(a, user, true);
    const plan_t = "<think>\nduration: 5\n</think>";
    const closed_res = try finalizeAbc(testing.allocator, a, .text, "X:1\nK:C\nC4|\n</abc>extra", chat, user, plan_t);
    defer if (closed_res.abc_out) |t| testing.allocator.free(t);
    try testing.expectEqualStrings("X:1\nK:C\nC4|\n", closed_res.abc_out.?);
    try testing.expect(std.mem.endsWith(u8, closed_res.music_text, "\n<abc>\nX:1\nK:C\nC4|\n</abc>\n\n"));

    const rec_res = try finalizeAbc(testing.allocator, a, .limit, "X:1\nK:C\nC4|trailing", chat, user, plan_t);
    defer if (rec_res.abc_out) |t| testing.allocator.free(t);
    try testing.expectEqualStrings("X:1\nK:C\nC4|\n", rec_res.abc_out.?);
    try testing.expect(std.mem.endsWith(u8, rec_res.music_text, "\n<abc>\nX:1\nK:C\nC4|\n</abc>\n\n"));

    const fb_res = try finalizeAbc(testing.allocator, a, .limit, "no header here", chat, user, plan_t);
    try testing.expect(fb_res.abc_out == null);
    try testing.expect(std.mem.indexOf(u8, fb_res.music_text, "use_abc: false<|im_end|>") != null);
}

test "acemusic stages: endsWithStopText detects </abc> across token boundaries" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try @import("plugin.zig").stageTinyPack(arena.allocator(), &tmp);
    const lm_dir = try std.fs.path.join(arena.allocator(), &.{ root, "lm" });
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const m = try lm_mod.Lm.load(testing.io, testing.allocator, lm_dir, 4, 2, s);
    defer m.deinit();

    const partial = try m.tok.encode(arena.allocator(), "C4D4|</ab");
    var no_alloc = std.testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 0 });
    try testing.expect(!try endsWithStopText(m, no_alloc.allocator(), partial, "</abc>"));
    const closed = try m.tok.encode(arena.allocator(), "X:1\nK:C\nC4D4|</abc>");
    try testing.expect(try endsWithStopText(m, testing.allocator, closed, "</abc>"));
}

test "acemusic stages: compose runs given score with header defaults and planned use_abc stage" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try @import("plugin.zig").stageTinyPack(arena.allocator(), &tmp);
    const lm_dir = try std.fs.path.join(arena.allocator(), &.{ root, "lm" });
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const m = try lm_mod.Lm.load(testing.io, testing.allocator, lm_dir, 4, 2, s);
    defer m.deinit();

    // Given score: returns normalized abc with trailing newline and injects scoreMetas defaults into condition.
    const raw_score = "X:1\nM:6/8\nQ:3/8=60\nK:Bb\nC4D4E4|";
    var cov = try compose(m, testing.allocator, .{
        .caption = "warm jazz",
        .lyrics = "",
        .seed = 3,
        .duration = 5,
        .score = raw_score,
    }, .{});
    defer cov.deinit(testing.allocator);
    try testing.expectEqualStrings("X:1\nM:6/8\nQ:3/8=60\nK:Bb\nC4D4E4|\n", cov.abc.?);
    try testing.expectEqual(@as(usize, 0), cov.abc_tokens);
    try testing.expectEqual(@as(u64, 0), cov.abc_ns);
    try testing.expect(std.mem.indexOf(u8, cov.caption, "- bpm: 90\n") != null);
    try testing.expect(std.mem.indexOf(u8, cov.caption, "- timesignature: 6\n") != null);
    try testing.expect(std.mem.indexOf(u8, cov.caption, "- keyscale: B♭ major\n") != null);

    // Explicit request fields override scoreMetas.
    var overridden = try compose(m, testing.allocator, .{
        .caption = "warm jazz",
        .lyrics = "",
        .seed = 3,
        .duration = 5,
        .bpm = 132,
        .keyscale = "D minor",
        .timesignature = "4",
        .score = raw_score,
    }, .{});
    defer overridden.deinit(testing.allocator);
    try testing.expect(std.mem.indexOf(u8, overridden.caption, "- bpm: 132\n") != null);
    try testing.expect(std.mem.indexOf(u8, overridden.caption, "- timesignature: 4\n") != null);
    try testing.expect(std.mem.indexOf(u8, overridden.caption, "- keyscale: D minor\n") != null);

    // A score exceeding ABC_LIMIT tokens is refused before any forward.
    var over: std.ArrayList(u8) = .empty;
    defer over.deinit(testing.allocator);
    try over.appendSlice(testing.allocator, "X:1\nK:C\n");
    for (0..(ABC_LIMIT / 3) + 2) |_| try over.appendSlice(testing.allocator, "C4|");
    try testing.expectError(error.ScoreTooLong, compose(m, testing.allocator, .{
        .caption = "warm jazz",
        .lyrics = "",
        .seed = 3,
        .duration = 5,
        .score = over.items,
    }, .{}));

    // Planned use_abc without a given score emits the "abc" stage tick, times it separately, and completes cleanly.
    const Seen = struct {
        abc: usize = 0,
        fn step(ctx: ?*anyopaque, stage: []const u8, _: u32, _: u32) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            if (std.mem.eql(u8, stage, "abc")) self.abc += 1;
        }
    };
    var seen: Seen = .{};
    var planned = try compose(m, testing.allocator, .{
        .caption = "lofi piano",
        .lyrics = "",
        .seed = 3,
        .duration = 5,
        .use_abc = true,
    }, .{ .ctx = &seen, .step = Seen.step });
    defer planned.deinit(testing.allocator);
    try testing.expect(seen.abc > 0 and seen.abc < 32);
    try testing.expectEqual(seen.abc, planned.abc_tokens);
    try testing.expect(planned.abc_ns > 0);
    try testing.expect(planned.abc != null);
    try testing.expect(planned.codes.len > 0);
}

test "acemusic stages: given fields cut the plan where it departs" {
    const a = testing.allocator;
    const plan = "<think>\nbpm: 120\ncaption: a song\nduration: 95\nkeyscale: C major\nlanguage: en\ntimesignature: 4\n</think>";
    // Every given field reads as given.
    try testing.expect(try givenPlanPrefix(a, plan, .{ .bpm = "120", .keyscale = "C major" }) == null);
    // A different value: cut at that line.
    const k = (try givenPlanPrefix(a, plan, .{ .keyscale = "A minor" })).?;
    defer a.free(k);
    try testing.expectEqualStrings("<think>\nbpm: 120\ncaption: a song\nduration: 95\nkeyscale: A minor\n", k);
    // A missing field: before the first later field of the plan's order.
    const short = "<think>\nbpm: 120\ncaption: a song\nkeyscale: C major\n</think>";
    const d = (try givenPlanPrefix(a, short, .{ .duration = "60" })).?;
    defer a.free(d);
    try testing.expectEqualStrings("<think>\nbpm: 120\ncaption: a song\nduration: 60\n", d);
}

test "acemusic stages: plan fields, duration rules and the DiT conditions" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const plan = try parsePlan(a, "<think>\nbpm: 96\ncaption: A warm acoustic ballad with\n  soft strings\nduration: 700\nkeyscale: 'E minor'\nlanguage: en, es\ntimesignature: 3\n</think>");
    try testing.expectEqualStrings("A warm acoustic ballad with soft strings", plan.caption.?);
    try testing.expectEqualStrings("E minor", plan.keyscale.?);
    try testing.expectEqual(@as(f64, 700), plan.duration.?);
    try testing.expectEqual(@as(f64, 600), try songSeconds(plan, false, 600));
    try testing.expectEqual(@as(f64, 30), try songSeconds(.{ .duration = 12 }, false, 600));
    try testing.expectEqual(@as(f64, 12), try songSeconds(.{ .duration = 12 }, true, 600));
    try testing.expectError(error.BadPlanDuration, parsePlan(a, "<think>\nduration: soon\n</think>"));
    try testing.expectEqual(@as(usize, 1500), try musicBudget(60));
    const replaced = try replaceDuration(a, "<think>\nbpm: 96\nduration: 700\n</think>", 600);
    try testing.expectEqualStrings("<think>\nbpm: 96\nduration: 600\n</think>", replaced);
    try testing.expectEqualStrings("en", ditLanguage(plan.language, "la la", "fr"));
    try testing.expectEqualStrings("zxx", ditLanguage(plan.language, "[Intro]\n[Outro]", "fr"));
    try testing.expectEqualStrings("fr", ditLanguage("unknown", "bonjour", "fr"));
    const c = try formatCondition(a, plan.caption.?, "la la", plan, 59.2, "en");
    try testing.expectEqualStrings("# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n# Caption\n" ++
        "A warm acoustic ballad with soft strings\n\n# Metas\n- bpm: 96\n- timesignature: 3\n- keyscale: E minor\n- duration: 60 seconds\n<|endoftext|>\n", c.caption);
    try testing.expectEqualStrings("# Languages\nen\n\n# Lyric\nla la<|endoftext|>\n", c.lyrics);
}

test "acemusic stages: truncation keeps exactly k with lowest-id ties, then the nucleus" {
    var scratch: [16]f32 = undefined;
    // Ties at the k-th value: the lowest ids fill the remaining places.
    var p = [_]f32{ 0.1, 0.3, 0.1, 0.1, 0.4 };
    truncate(&p, 1.0, 3, &scratch);
    try testing.expectApproxEqAbs(@as(f32, 0.1 / 0.8), p[0], 1e-6);
    try testing.expectEqual(@as(f32, 0), p[2]);
    try testing.expectEqual(@as(f32, 0), p[3]);
    // top-p: the token that crosses the bound is kept.
    var q = [_]f32{ 0.5, 0.3, 0.2 };
    truncate(&q, 0.6, 0, &scratch);
    try testing.expectApproxEqAbs(@as(f32, 0.5 / 0.8), q[0], 1e-6);
    try testing.expectEqual(@as(f32, 0), q[2]);
    // The draw is seeded and stays in the kept set.
    var prng = std.Random.DefaultPrng.init(7);
    var logits = [_]f32{ 0, 5, -std.math.inf(f32), 4 };
    const t = draw(&logits, &.{}, .{ .temperature = 1, .top_k = 2, .top_p = 1, .penalty = 1, .window = 0 }, prng.random().float(f64), &scratch);
    try testing.expect(t == 1 or t == 3);
}

test "acemusic stages: a failed LM step anywhere in the stages returns its error without a double free" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try @import("plugin.zig").stageTinyPack(arena.allocator(), &tmp);
    const lm_dir = try std.fs.path.join(arena.allocator(), &.{ root, "lm" });
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var failing = std.testing.FailingAllocator.init(testing.allocator, .{});
    const m = try lm_mod.Lm.load(testing.io, failing.allocator(), lm_dir, 4, 2, s);
    defer m.deinit();
    const req: Request = .{ .caption = "lofi piano", .lyrics = "", .seed = 3, .duration = 5 };
    // Fail the LM's k-th allocation from here on: the prefill, then the first decode steps of the plan.
    var failures: usize = 0;
    for (0..200) |k| {
        failing.fail_index = failing.alloc_index + k;
        failing.has_induced_failure = false;
        var song = compose(m, testing.allocator, req, .{}) catch |err| {
            try testing.expectEqual(error.OutOfMemory, err);
            failures += 1;
            continue;
        };
        song.deinit(testing.allocator);
        break;
    }
    failing.fail_index = std.math.maxInt(usize);
    try testing.expect(failures > 0);
}

test "acemusic stages: the device draw picks what the host draw picks, every rule" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const rules = [_]Sampling{ Sampling.music, Sampling.plan, .{ .temperature = 0.7, .top_k = 5, .top_p = 1.0, .penalty = 1.5, .window = 8 } };
    var prng = std.Random.DefaultPrng.init(5);
    const rnd = prng.random();
    var scratch: [128]f32 = undefined;
    for (0..90) |case| {
        const cfg = rules[case % rules.len];
        const v: usize = if (case % 2 == 0) 300 else 5000;
        const logits = try a.alloc(f32, v);
        defer a.free(logits);
        // bf16-rounded values, the head's own width, so ties at the cut are common; some share the peak exactly.
        for (logits) |*x| x.* = @bitCast(@as(u32, @bitCast(rnd.floatNorm(f32) * 3)) & 0xffff0000);
        for (0..case % 4) |_| logits[rnd.uintLessThan(usize, v)] = 9;
        var history: [70]u32 = undefined;
        const hist = history[0..rnd.uintLessThan(usize, history.len)];
        for (hist) |*h| h.* = rnd.uintLessThan(u32, 12) * @as(u32, @intCast(v / 12));
        const blocked: ?[2]u32 = if (cfg.penalty == 1.0) .{ @intCast(v / 2), @intCast(v / 2 + v / 8) } else null;
        const u = rnd.float(f64);
        const host = try a.dupe(f32, logits);
        defer a.free(host);
        if (blocked) |b| @memset(host[b[0]..b[1]], -std.math.inf(f32));
        const want = draw(host, hist, cfg, u, &scratch);
        var d = try GpuDraw.init(a, s, v, cfg, hist, blocked);
        defer d.deinit();
        const arr = mlx.mlx_array_new_data(logits.ptr, &[_]c_int{@intCast(v)}, 1, .float32);
        defer _ = mlx.mlx_array_free(arr);
        const p = try d.pick(arr, null, u);
        defer _ = mlx.mlx_array_free(p);
        try mlx.check(mlx.mlx_array_eval(p));
        try testing.expectEqual(want, @as(u32, @intCast(mlx.mlx_array_data_int32(p).?[0])));
    }
}

test "acemusic stages: the pipelined device loop draws the host loop's plan and codes" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try @import("plugin.zig").stageKernelLmPack(arena.allocator(), &tmp);
    const m = try lm_mod.Lm.load(testing.io, testing.allocator, try std.fs.path.join(arena.allocator(), &.{ root, "lm" }), 4, 2, mlx.gpuStream());
    defer m.deinit();
    const prefix = [_]u32{ 257, 10, 65, 66, 67, 258, 10 };
    for ([_]struct { lm_mod.Head, Sampling, usize }{ .{ .music, Sampling.music, 120 }, .{ .full, Sampling.plan, 60 }, .{ .full, Sampling.abc, 60 } }) |c| {
        var got: [2]std.ArrayList(u32) = .{ .empty, .empty };
        defer for (&got) |*g| g.deinit(testing.allocator);
        for (&got, [_]bool{ true, false }) |*g, host| {
            m.host_sampling = host;
            _ = try sample(m, testing.allocator, &prefix, g, c[0], c[1], c[2], 11, &keepNone, true, null, "test", .{});
        }
        try testing.expect(got[0].items.len > 0);
        try testing.expectEqualSlices(u32, got[0].items, got[1].items);
    }
}

test "acemusic lm: a verify committed to k rows leaves the session where feeding those k rows does" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try @import("plugin.zig").stageKernelLmPack(arena.allocator(), &tmp);
    const m = try lm_mod.Lm.load(testing.io, testing.allocator, try std.fs.path.join(arena.allocator(), &.{ root, "lm" }), 4, 2, mlx.gpuStream());
    defer m.deinit();
    if (!try m.verifies()) return error.SkipZigTest; // this GPU refuses the verify fold's threadgroup
    const prefix = [_]u32{ 257, 10, 65, 66, 67, 258, 10 };
    const rows = [_]u32{ 70, 71, 72, 73, 74 };
    for ([_]c_int{ 1, 3, 5 }) |kept| {
        var verified = try m.session(32);
        defer verified.deinit();
        var fed = try m.session(32);
        defer fed.deinit();
        m.a.free(try m.feed(&verified, &prefix, .full));
        m.a.free(try m.feed(&fed, &prefix, .full));
        {
            var g = Graph.init(testing.allocator, m.s);
            defer g.deinit();
            const r = try m.forward(&verified, try g.fromSlice(u32, &rows, &.{5}), .full, .{ .all_rows = true, .capture = true });
            _ = try g.adopt(r.logits.?);
            try verified.evalWith(&.{}, null, false);
            try verified.commit(5, kept);
        }
        m.a.free(try m.feed(&fed, rows[0..@intCast(kept)], .full));
        const got = try m.feed(&verified, &.{90}, .full);
        defer m.a.free(got);
        const want = try m.feed(&fed, &.{90}, .full);
        defer m.a.free(want);
        try oracle.expectClose(got, want, 0.9995, 1e-2, "verify then commit");
        // Each kept row matters: a commit one row late lands further from the fed session than the right one.
        if (kept < 5) {
            var late = try m.session(32);
            defer late.deinit();
            m.a.free(try m.feed(&late, &prefix, .full));
            m.a.free(try m.feed(&late, rows[0..@intCast(kept + 1)], .full));
            const wrong = try m.feed(&late, &.{90}, .full);
            defer m.a.free(wrong);
            try testing.expect(distance(got, want) * 4 < distance(wrong, want));
        }
    }
}

test "acemusic stages: drafted rounds are seeded, and draw the plain loop's codes in distribution" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try @import("plugin.zig").stageKernelLmPack(arena.allocator(), &tmp);
    try @import("plugin.zig").stageDrafter(arena.allocator(), &tmp);
    const m = try lm_mod.Lm.load(testing.io, testing.allocator, try std.fs.path.join(arena.allocator(), &.{ root, "lm" }), 4, 2, mlx.gpuStream());
    defer m.deinit();
    try m.attachDrafter(testing.io, try std.fs.path.join(arena.allocator(), &.{ root, "drafter" }), 4);
    const dr = m.drafter orelse return error.SkipZigTest; // left out where this GPU refuses the verify fold
    const prefix = [_]u32{ 257, 10, 65, 66, 67, 258, 10 };
    var twice: [2]std.ArrayList(u32) = .{ .empty, .empty };
    defer for (&twice) |*r| r.deinit(testing.allocator);
    for (&twice) |*r| _ = try sample(m, testing.allocator, &prefix, r, .music, Sampling.music, 200, 11, &keepNone, false, null, "test", .{});
    try testing.expectEqualSlices(u32, twice[0].items, twice[1].items);
    // The codes' histograms (and the stop as one more bin) over seeded runs, drafted against plain: within sampling
    // noise at 2000 draws each.
    const bins = m.music_ids.len + 1;
    var hist: [2][32]f64 = @splat(@splat(0));
    for ([_]bool{ true, false }, 0..) |drafted, h| {
        m.drafter = if (drafted) dr else null;
        defer m.drafter = dr;
        var count: usize = 0;
        var seed: u64 = if (drafted) 1000 else 5000;
        while (count < 2000) : (seed += 1) {
            var ids: std.ArrayList(u32) = .empty;
            defer ids.deinit(testing.allocator);
            const stop = try sample(m, testing.allocator, &prefix, &ids, .music, Sampling.music, 400, seed, &keepNone, false, null, "test", .{});
            for (ids.items) |id| hist[h][std.mem.indexOfScalar(u32, m.music_ids, id).?] += 1;
            if (stop == .token) hist[h][bins - 1] += 1;
            count += ids.items.len + @intFromBool(stop == .token);
        }
        for (hist[h][0..bins]) |*x| x.* /= @floatFromInt(count);
    }
    var tv: f64 = 0;
    for (hist[0][0..bins], hist[1][0..bins]) |x, y| tv += @abs(x - y) / 2;
    std.debug.print("[acemusic-test] drafted vs plain codes: total variation {d:.4}\n", .{tv});
    try testing.expect(tv < 0.08);
}

test "acemusic stages: a GPU that refuses the verify fold leaves the drafter out and samples plainly" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try @import("plugin.zig").stageKernelLmPack(arena.allocator(), &tmp);
    try @import("plugin.zig").stageDrafter(arena.allocator(), &tmp);
    const m = try lm_mod.Lm.load(testing.io, testing.allocator, try std.fs.path.join(arena.allocator(), &.{ root, "lm" }), 4, 2, mlx.gpuStream());
    defer m.deinit();
    // 2048 threads exceed every Apple GPU's per-threadgroup limit, the way 1024 exceeds some.
    const gdn_decode = @import("../../sdk/blocks/gdn/decode.zig");
    gdn_decode.fold_nt_override = 2048;
    defer gdn_decode.fold_nt_override = null;
    try m.attachDrafter(testing.io, try std.fs.path.join(arena.allocator(), &.{ root, "drafter" }), 4);
    const prefix = [_]u32{ 257, 10, 65, 66, 67, 258, 10 };
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(testing.allocator);
    _ = try sample(m, testing.allocator, &prefix, &ids, .music, Sampling.music, 64, 11, &keepNone, false, null, "test", .{});
    try testing.expect(m.drafter == null);
    try testing.expect(ids.items.len > 0);
}

fn distance(x: []const f32, y: []const f32) f64 {
    var sum: f64 = 0;
    for (x, y) |p, q| sum += (p - q) * (p - q);
    return @sqrt(sum);
}

// Env-gated oracle: ACEMUSIC_LM_CHAT + ACEMUSIC_DIT_CAPTION/LYRICS, fed by tests/dump_acemusic_fixtures.py.

test "acemusic stages oracle: the chat prompt and the DiT conditions are the reference's bytes" {
    const a = testing.allocator;
    const want_chat = try oracle.bytes(a, .ACEMUSIC_LM_CHAT);
    defer a.free(want_chat);
    const want_caption = try oracle.bytes(a, .ACEMUSIC_DIT_CAPTION);
    defer a.free(want_caption);
    const want_lyrics = try oracle.bytes(a, .ACEMUSIC_DIT_LYRICS);
    defer a.free(want_lyrics);
    // The dump script's request.
    const caption = "lofi piano with soft drums";
    const lyrics = "[Instrumental]";
    const user = try userPrompt(a, caption, lyrics);
    defer a.free(user);
    const chat = try chatPrompt(a, user, false);
    defer a.free(chat);
    try testing.expectEqualStrings(want_chat, chat);
    const plan: Plan = .{ .bpm = "80", .timesignature = "4", .keyscale = "C major" };
    const c = try formatCondition(a, caption, lyrics, plan, 5.0, ditLanguage(null, lyrics, "en"));
    defer a.free(c.caption);
    defer a.free(c.lyrics);
    try testing.expectEqualStrings(want_caption, c.caption);
    try testing.expectEqualStrings(want_lyrics, c.lyrics);
}

test "acemusic stages: penalty counts repeated codes per verify row and ignores padding" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var g = Graph.init(testing.allocator, s);
    defer g.deinit();
    const win = try g.fromSlice(i32, &.{ 4, 4, 0, 0, 3, 3, 1, 3 }, &.{ 2, 4 });
    const want = try g.fromSlice(f32, &.{ 2, 0, 0, 0, 0, 1, 0, 3 }, &.{ 2, 4 });
    try ops.expectBitEqual(try penaltyCounts(&g, win, 4), want);
    try ops.expectBitEqual(try penaltyCounts(&g, try g.reshape(win, &.{8}), 4), try g.fromSlice(f32, &.{ 2, 1, 0, 3 }, &.{4}));
}

test "acemusic stages: block top-k matches a full sort with ties and tail winners" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var g = Graph.init(testing.allocator, s);
    defer g.deinit();
    var data: [2 * 32770]f32 = undefined;
    for (&data, 0..) |*v, i| v.* = @floatFromInt(i % 37);
    data[32769] = 50;
    data[32770] = 60;
    const x = try g.fromSlice(f32, &data, &.{ 2, 32770 });
    const full = try g.call(mlx.mlx_sort_axis, .{ try g.neg(x), -1 });
    try ops.expectBitEqual(try sortedTop(&g, x, 100), try g.neg(try g.sliceAxis(full, 1, 0, 100)));
    const row = try g.reshape(try g.sliceAxis(x, 0, 0, 1), &.{32770});
    try ops.expectBitEqual(try sortedTop(&g, row, 100), try g.reshape(try g.slice(try g.neg(full), &.{ 0, 0 }, &.{ 1, 100 }), &.{100}));
}
