//! The language model's two stages as the reference drives them on its non-score path (`acemusic/lm/stages.py`,
//! `lm/contract.py`, `lm/conditions.py`): the plan (a YAML block between <think> and </think>: bpm, caption,
//! duration, keyscale, language, timesignature), then the music tokens (25 per second), then the DiT's two condition
//! texts.
//!
//! - The prompt is byte-identical to the reference's (`build_chat_prompt` with `use_abc: false`).
//! - Values the request gives (bpm, keyscale, timesignature, duration) are written into the plan as the model writes
//!   it (`given_plan_prefix`): where the plan departs from one, it is cut there, the field written as given, and the
//!   model goes on.
//! - A plan that does not close or does not parse is drawn again (five tries, each with its own seed).
//! - Sampling per stage is the reference's default (`options.SAMPLING_DEFAULTS`) with its truncation rule (top-k with
//!   lowest-id ties, then top-p on the renormalized rest) and window penalty. The draws are this engine's own seeded
//!   generator, so a seed is reproducible here, not across implementations.
//!
//! Not ported: the ABC score stage (`use_abc` is always false), covers, py3langid (a plan with no language falls back
//! to the request's `vocal_language`, else "en"), the draft model (speculative decoding changes speed, not the
//! distribution).

const std = @import("std");

pub const SYSTEM_PROMPT = "# Instruction\nGenerate audio semantic tokens based on the given conditions:";
pub const MUSIC_RATE_HZ = 25;
pub const MAX_DURATION_SECONDS = 600;
pub const MIN_AUTOMATIC_SECONDS = 30;
pub const PLAN_LIMIT = 1024;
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

/// `contract.build_chat_prompt(user + "\n\n# Reference\nnone\nuse_abc: false")`.
pub fn chatPrompt(a: std.mem.Allocator, user: []const u8) ![]u8 {
    return std.fmt.allocPrint(a, "<|im_start|>system\n{s}<|im_end|>\n<|im_start|>user\n{s}\n\n# Reference\nnone\nuse_abc: false<|im_end|>\n<|im_start|>assistant\n", .{ SYSTEM_PROMPT, user });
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
/// softmax at the temperature in f32, the truncation rule, then a draw from `rng`. `scratch` holds `top_k` floats.
pub fn draw(logits: []f32, history: []const u32, cfg: Sampling, rng: std.Random, scratch: []f32) u32 {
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
    var u = rng.float(f64) * mass;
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

// ── the driver ──

const lm_mod = @import("lm.zig");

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
};

/// Called once per generated token with the stage's name; an error stops the stage.
pub const Tick = struct {
    ctx: ?*anyopaque = null,
    step: ?*const fn (ctx: ?*anyopaque, stage: []const u8, done: u32, total: u32) anyerror!void = null,

    fn at(t: Tick, stage: []const u8, done: usize, total: usize) !void {
        if (t.step) |f| try f(t.ctx, stage, @intCast(done), @intCast(total));
    }
};

/// The LM's result: the 25 Hz codes and the DiT's two condition texts (all owned by the caller's allocator).
pub const Song = struct {
    codes: []u32,
    caption: []u8,
    lyrics: []u8,
    seconds: f64,

    pub fn deinit(s: *Song, a: std.mem.Allocator) void {
        a.free(s.codes);
        a.free(s.caption);
        a.free(s.lyrics);
    }
};

const Stop = enum { token, limit };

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
    const scratch = try a.alloc(f32, if (cfg.top_k > 0) cfg.top_k else m.vocab);
    defer a.free(scratch);
    var history: std.ArrayList(u32) = .empty;
    defer history.deinit(a);
    var logits = try m.feed(&sess, start, head);
    defer a.free(logits);
    while (ids.items.len < limit) {
        if (head == .full) {
            const lo: usize = m.first_music;
            @memset(logits[lo..@min(logits.len, lo + m.music_tokens)], -std.math.inf(f32));
        }
        const pick = draw(logits, history.items, cfg, prng.random(), scratch);
        const id: u32 = if (head == .music) m.music_ids[pick] else pick;
        if (m.isStop(id) or (head == .full and id == m.think_end)) {
            if (keep_stop(m, id)) try ids.append(a, id);
            return .token;
        }
        try ids.append(a, id);
        try history.append(a, pick);
        try tick.at(stage, ids.items.len, limit);
        if (ids.items.len >= limit) break;
        a.free(logits);
        logits = try m.feed(&sess, &.{id}, head);
    }
    return .limit;
}

fn keepThinkEnd(m: *const lm_mod.Lm, id: u32) bool {
    return id == m.think_end;
}

fn keepNone(m: *const lm_mod.Lm, id: u32) bool {
    _ = .{ m, id };
    return false;
}

/// The plan and the music, then the DiT's conditions (`lm/stages.py` `compose` without the score stage).
pub fn compose(m: *const lm_mod.Lm, a: std.mem.Allocator, req: Request, tick: Tick) !Song {
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const user = try userPrompt(arena, req.caption, req.lyrics);
    const chat = try chatPrompt(arena, user);
    const prefix = try m.tok.encode(arena, chat);

    var given: Given = .{ .keyscale = req.keyscale, .timesignature = req.timesignature };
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
        const stop = try sample(m, a, prefix, &ids, .full, Sampling.plan, PLAN_LIMIT, seed, &keepThinkEnd, "plan", tick);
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

    // The music: 25 codes a second on the music head, the reference's budget (the request's duration, else the cap).
    const music_prefix = try m.tok.encode(arena, try std.mem.concat(arena, u8, &.{ chat, plan_text, "\n\n" }));
    const limit = try musicBudget(req.duration orelse MAX_DURATION_SECONDS);
    ids.clearRetainingCapacity();
    _ = try sample(m, a, music_prefix, &ids, .music, Sampling.music, limit, req.seed +% 1, &keepNone, "music", tick);
    if (ids.items.len == 0) return error.NoMusic;
    const codes = try a.alloc(u32, ids.items.len);
    errdefer a.free(codes);
    for (ids.items, codes) |id, *c| c.* = id - m.first_music;

    const language = ditLanguage(plan.language, req.lyrics, req.vocal_language);
    const cond = try formatCondition(a, plan.caption orelse strip(req.caption), req.lyrics, plan, seconds, language);
    return .{ .codes = codes, .caption = cond.caption, .lyrics = cond.lyrics, .seconds = seconds };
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
    const chat = try chatPrompt(a, inst);
    defer a.free(chat);
    try testing.expectEqualStrings("<|im_start|>system\n# Instruction\nGenerate audio semantic tokens based on the given conditions:<|im_end|>\n" ++
        "<|im_start|>user\n# Caption\npiano\n\n# Lyric\n[Instrumental]\n\n\n# Reference\nnone\nuse_abc: false<|im_end|>\n<|im_start|>assistant\n", chat);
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
    const t = draw(&logits, &.{}, .{ .temperature = 1, .top_k = 2, .top_p = 1, .penalty = 1, .window = 0 }, prng.random(), &scratch);
    try testing.expect(t == 1 or t == 3);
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
    const chat = try chatPrompt(a, user);
    defer a.free(chat);
    try testing.expectEqualStrings(want_chat, chat);
    const plan: Plan = .{ .bpm = "80", .timesignature = "4", .keyscale = "C major" };
    const c = try formatCondition(a, caption, lyrics, plan, 5.0, ditLanguage(null, lyrics, "en"));
    defer a.free(c.caption);
    defer a.free(c.lyrics);
    try testing.expectEqualStrings(want_caption, c.caption);
    try testing.expectEqualStrings(want_lyrics, c.lyrics);
}
