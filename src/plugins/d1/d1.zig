//! LiquidAI d1 typed decisions: an answer is a softmax over option tokens at the answer slot. The prompt, option
//! codes and readout mirror the cards' own package (`prompt.py`, `api.py`). D1-3B (an LFM2.5-VL trunk, causal): the
//! state runs once and each question restores its caches (`dtrunk.scoreBranches`), read at the LM head. d1-2B and
//! d1-Omni-2B (an LFM3 trunk, `d1_attention: set`): the state and its questions in one row (`set.zig`), read at each
//! question's slots against the tied embedding, through the card's calibration.
const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const json = @import("../../sdk/decision/json.zig");
const dtrunk = @import("../../sdk/decision/trunk.zig");
const tokenizer_mod = @import("../../sdk/tokenizer/tokenizer.zig");
const lfm2 = @import("../lfm2/plugin.zig");
const lfm3 = @import("../lfm3/plugin.zig");
const quant_abi = @import("../../abi/quant.zig");
const params = @import("../../sdk/quant/params.zig");
const fp8_rows = @import("../../sdk/quant/fp8_rows.zig");
const qmatmulBits = @import("../../sdk/blocks/linear/qmatmul.zig").qmatmulBits;
const array = @import("../../mlx/array.zig");
const set = @import("set.zig");
const pictures = @import("pictures.zig");
const abi = @import("../../abi/plugin.zig");
const image_pixels = @import("../../sdk/media/image_pixels.zig");
const tooThin = @import("../../sdk/vision/qwen_vision.zig").tooThin;
const weights_load = @import("../../sdk/weights/load.zig");
const testing = std.testing;

const A = mlx.mlx_array;
const S = mlx.mlx_stream;
const free = dtrunk.free;

const BOS = "<|startoftext|>";
const IM_START = "<|im_start|>";
const IM_END = "<|im_end|>";
/// What LFM3's template writes before a non-thinking answer (d1-2B's `LEAD`).
const LEAD = "<think></think>";
const MAX_OPTIONS = 255;
const MAX_SCORE_LEVELS = 10;
/// The most values an estimate's grid reads (`prompt.Estimate.grid`).
const MAX_GRID = 128;

/// prompt.py's `_FALLBACK_POOL`: the codes tried, in order, once a label's own code is not one token.
const POOL_LEN = 26 + 100 + 26 + 200 + 26 * 26;
const FALLBACK_POOL: [POOL_LEN][]const u8 = blk: {
    @setEvalBranchQuota(100_000);
    var pool: [POOL_LEN][]const u8 = undefined;
    var n: usize = 0;
    for ('A'..'Z' + 1) |c| {
        pool[n] = &[_]u8{c};
        n += 1;
    }
    for (0..100) |i| {
        pool[n] = std.fmt.comptimePrint("{d:0>2}", .{i});
        n += 1;
    }
    for ('a'..'z' + 1) |c| {
        pool[n] = &[_]u8{c};
        n += 1;
    }
    for (0..200) |i| {
        pool[n] = std.fmt.comptimePrint("#{d}", .{i});
        n += 1;
    }
    for ('A'..'Z' + 1) |x| {
        for ('A'..'Z' + 1) |y| {
            pool[n] = &[_]u8{ x, y };
            n += 1;
        }
    }
    break :blk pool;
};

/// What a checkpoint's config.json chooses (`D1Config`): D1-3B is every default.
pub const Variant = struct {
    /// `d1_attention: set` (d1-2B): one row per group of questions, read at their slots.
    set: bool = false,
    /// A pack with a `vision_config`: its tower reads pictures (D1-3B's only once its weights are found).
    vision: bool = false,
    set_size: u32 = 4,
    /// `d1_codes`: past 26 options, 00.. (1) or AA, AB.. (2).
    codes: u8 = 1,
    /// `d1_numbers`: a grid reads the tokenizer's own number tokens where every value is one.
    numbers: bool = false,
    /// `d1_vision_max_pixels`: a picture's pixel budget before the processor (`cap_pixels`); 0 = the processor's own.
    vision_max_pixels: u32 = 0,
};

/// One request picture, RGB8 with any alpha dropped (PIL's `convert("RGB")`).
pub const Image = struct {
    rgb: []u8,
    w: u32,
    h: u32,
};

/// The most pictures one request carries.
const MAX_IMAGES = 16;
/// Bounds on what a small file may decode to, one picture (every 64 MP camera's photo passes) and a whole request.
const MAX_IMAGE_PIXELS = 64 << 20;
const MAX_REQUEST_PIXELS = 2 * MAX_IMAGE_PIXELS;

/// Checks an encoded picture's header before its pixels are decoded; `total` runs over the request's pictures.
fn checkSize(encoded: []const u8, total: *u64) !void {
    const size = image_pixels.nativeSize(encoded) orelse return error.D1BadImages;
    if (tooThin(size.h, size.w)) return error.D1ImageTooThin;
    const px = @as(u64, size.w) * size.h;
    if (px > MAX_IMAGE_PIXELS) return error.D1ImageTooLarge;
    total.* += px;
    if (total.* > MAX_REQUEST_PIXELS) return error.D1ImagesTooLarge;
}

/// A request's `images` (data URIs or bare base64), decoded; `vision`: the pack reads pictures.
pub fn decodeImages(a: std.mem.Allocator, value: ?std.json.Value, vision: bool) ![]Image {
    const v = value orelse return a.alloc(Image, 0);
    if (v == .null) return a.alloc(Image, 0);
    if (v != .array or v.array.items.len > MAX_IMAGES) return error.D1BadImages;
    if (v.array.items.len != 0 and !vision) return error.D1TextOnly;
    const out = try a.alloc(Image, v.array.items.len);
    var done: usize = 0;
    var total: u64 = 0;
    errdefer {
        for (out[0..done]) |im| a.free(im.rgb);
        a.free(out);
    }
    for (v.array.items, out) |item, *im| {
        if (item != .string) return error.D1BadImages;
        var b64 = item.string;
        if (std.mem.startsWith(u8, b64, "http:") or std.mem.startsWith(u8, b64, "https:")) return error.D1ImageUrlUnsupported;
        if (std.mem.startsWith(u8, b64, "data:")) b64 = b64[(std.mem.indexOfScalar(u8, b64, ',') orelse return error.D1BadImages) + 1 ..];
        const dec = std.base64.standard.Decoder;
        const bytes = try a.alloc(u8, dec.calcSizeForSlice(b64) catch return error.D1BadImages);
        defer a.free(bytes);
        dec.decode(bytes, b64) catch return error.D1BadImages;
        try checkSize(bytes, &total);
        const rgba = image_pixels.decodeRgba(a, bytes) orelse return error.D1BadImages;
        defer rgba.deinit(a);
        const n = @as(usize, rgba.w) * rgba.h;
        const rgb = try a.alloc(u8, n * 3);
        for (0..n) |i| @memcpy(rgb[i * 3 ..][0..3], rgba.pix[i * 4 ..][0..3]);
        im.* = .{ .rgb = rgb, .w = rgba.w, .h = rgba.h };
        done += 1;
    }
    return out;
}

/// With pictures, splitting the questions may not be enough, so that refusal is worded apart.
fn tooManyTokens(images: []const Image) error{ D1TooManyPictureTokens, TooManyInputTokens } {
    return if (images.len > 0) error.D1TooManyPictureTokens else error.TooManyInputTokens;
}

pub fn freeImages(a: std.mem.Allocator, images: []Image) void {
    for (images) |im| a.free(im.rgb);
    a.free(images);
}

/// `number` is an estimate over a range; a number READ from the state (no `range`) is one of the typed reads.
pub const Kind = enum { noul, choice, score, number };

pub const Question = struct {
    /// Borrowed from the parsed request.
    id: []const u8,
    kind: Kind,
    instructions: []u8,
    /// choice: the option labels; score: the level names (the legend).
    labels: [][]u8 = &.{},
    /// choice: each option's text: its description, else its label (`_` as spaces unless `multiple`).
    texts: [][]u8 = &.{},
    /// noul: the `[yes, no]` criteria text, null when the criteria object is absent or empty.
    noul: ?[2][]u8 = null,
    /// choice: each option its own yes or no.
    multiple: bool = false,
    /// number: the grid it is estimated on, and its unit.
    grid: set.Grid = .{ .low = 0, .high = 1, .size = 2 },
    unit: ?[]u8 = null,

    pub fn deinit(self: *Question, a: std.mem.Allocator) void {
        a.free(self.instructions);
        for (self.labels) |s| a.free(s);
        a.free(self.labels);
        for (self.texts) |s| a.free(s);
        a.free(self.texts);
        if (self.noul) |n| for (n) |s| a.free(s);
        if (self.unit) |u| a.free(u);
    }

    /// A typed answer (`prompt.typed`): read at its own slots, answered in its own shape, never tempered.
    pub fn typed(self: *const Question) bool {
        return self.kind == .number or self.multiple;
    }
};

pub const Questions = struct {
    qs: []Question,

    /// The SystemOne question schema: a non-empty object of questions, in request order.
    pub fn init(a: std.mem.Allocator, v: std.json.Value, max_questions: usize) !Questions {
        if (v != .object or v.object.count() == 0) return error.D1NoQuestions;
        if (v.object.count() > max_questions) return error.TooManyQuestions;
        var list: std.ArrayList(Question) = .empty;
        errdefer {
            for (list.items) |*q| q.deinit(a);
            list.deinit(a);
        }
        var it = v.object.iterator();
        while (it.next()) |kv| try list.append(a, try parseQuestion(a, kv.key_ptr.*, kv.value_ptr.*));
        return .{ .qs = try list.toOwnedSlice(a) };
    }

    pub fn deinit(self: *Questions, a: std.mem.Allocator) void {
        for (self.qs) |*q| q.deinit(a);
        a.free(self.qs);
    }
};

fn parseQuestion(a: std.mem.Allocator, id: []const u8, v: std.json.Value) !Question {
    if (v != .object) return error.D1BadQuestion;
    const o = v.object;
    const tv = o.get("type") orelse return error.D1BadType;
    if (tv != .string) return error.D1BadType;
    const kind = std.meta.stringToEnum(Kind, tv.string) orelse {
        for ([_][]const u8{ "text", "date", "box", "boxes" }) |t| if (std.mem.eql(u8, tv.string, t)) return error.D1TypeUnserved;
        return error.D1BadType;
    };
    if (kind == .number and o.get("range") == null) return error.D1TypeUnserved;
    if (kind != .number and (o.get("range") != null or o.get("step") != null)) return error.D1BadRange;
    const multiple = if (o.get("multiple")) |m| m == .bool and m.bool else false;
    if (multiple and kind != .choice) return error.D1BadMultiple;
    const iv = o.get("instructions") orelse return error.D1BadInstructions;
    if (iv != .string or std.mem.trim(u8, iv.string, " \t\r\n").len == 0) return error.D1BadInstructions;
    var q: Question = .{ .id = id, .kind = kind, .instructions = try a.dupe(u8, iv.string), .multiple = multiple };
    errdefer q.deinit(a);
    const crit = o.get("criteria");
    switch (kind) {
        .noul => if (crit) |cv| switch (cv) {
            .null => {},
            .object => |m| if (m.count() > 0) {
                const yes = try criteriaText(a, m.get("true"));
                errdefer a.free(yes);
                q.noul = .{ yes, try criteriaText(a, m.get("false")) };
            },
            else => return error.D1NoulCriteria,
        },
        .choice => {
            const cv = crit orelse return error.D1ChoiceCriteria;
            switch (cv) {
                .object => |m| {
                    if (m.count() == 0 or m.count() > MAX_OPTIONS) return error.D1ChoiceCriteria;
                    var labels: std.ArrayList([]u8) = .empty;
                    var texts: std.ArrayList([]u8) = .empty;
                    errdefer {
                        for (labels.items) |s| a.free(s);
                        labels.deinit(a);
                        for (texts.items) |s| a.free(s);
                        texts.deinit(a);
                    }
                    var it = m.iterator();
                    while (it.next()) |kv| {
                        const label = try a.dupe(u8, kv.key_ptr.*);
                        try labels.append(a, label);
                        try texts.append(a, try optionText(a, label, kv.value_ptr.*, multiple));
                    }
                    q.labels = try labels.toOwnedSlice(a);
                    q.texts = try texts.toOwnedSlice(a);
                },
                .array => |arr| {
                    if (arr.items.len == 0 or arr.items.len > MAX_OPTIONS) return error.D1ChoiceCriteria;
                    for (arr.items, 0..) |x, i| {
                        if (x != .string) return error.D1ChoiceCriteria;
                        for (arr.items[0..i]) |y| if (std.mem.eql(u8, x.string, y.string)) return error.D1ChoiceCriteria;
                    }
                    // Emptied before any allocation can fail, so `deinit` frees only what was set.
                    q.labels = try a.alloc([]u8, arr.items.len);
                    @memset(q.labels, &.{});
                    q.texts = try a.alloc([]u8, arr.items.len);
                    @memset(q.texts, &.{});
                    for (arr.items, q.labels, q.texts) |x, *label, *text| {
                        label.* = try a.dupe(u8, x.string);
                        text.* = try optionText(a, label.*, .null, multiple);
                    }
                },
                else => return error.D1ChoiceCriteria,
            }
        },
        .score => {
            const cv = crit orelse return error.D1ScoreCriteria;
            if (cv != .array or cv.array.items.len < 2 or cv.array.items.len > MAX_SCORE_LEVELS) return error.D1ScoreCriteria;
            for (cv.array.items) |x| if (x != .string) return error.D1ScoreCriteria;
            q.labels = try a.alloc([]u8, cv.array.items.len);
            @memset(q.labels, &.{});
            for (cv.array.items, q.labels) |x, *s| s.* = try a.dupe(u8, x.string);
        },
        .number => {
            q.grid = try parseGrid(o);
            if (o.get("unit")) |u| switch (u) {
                .null => {},
                .string => |s| q.unit = try a.dupe(u8, s),
                else => return error.D1BadRange,
            };
        },
    }
    return q;
}

/// `prompt.as_question`'s estimate: `range` [low, high], low < high, and an optional `step` above 0 that divides it;
/// the grid holds every step, at most 128 values (128 without a step).
fn parseGrid(o: std.json.ObjectMap) !set.Grid {
    const r = o.get("range").?;
    if (r != .array or r.array.items.len != 2) return error.D1BadRange;
    const low = numberValue(r.array.items[0]) orelse return error.D1BadRange;
    const high = numberValue(r.array.items[1]) orelse return error.D1BadRange;
    if (!(low < high) or !std.math.isFinite(high - low)) return error.D1BadRange;
    var size: u32 = MAX_GRID;
    if (o.get("step")) |sv| if (sv != .null) {
        const step = numberValue(sv) orelse return error.D1BadRange;
        const n = (high - low) / step;
        if (!(step > 0) or !std.math.approxEqRel(f64, n, @round(n), 1e-9)) return error.D1BadRange;
        size = @intFromFloat(@min(@as(f64, MAX_GRID), @round(n) + 1));
    };
    const hv = r.array.items[1];
    return .{ .low = low, .high = high, .size = size, .high_text = if (hv == .number_string) hv.number_string else "" };
}

/// A request number (kept as its text by `parseRequestJson`) as a finite f64.
fn numberValue(v: std.json.Value) ?f64 {
    const x = switch (v) {
        .integer => |i| @as(f64, @floatFromInt(i)),
        .float => |f| f,
        .number_string => |t| std.fmt.parseFloat(f64, t) catch return null,
        else => return null,
    };
    return if (std.math.isFinite(x)) x else null;
}

/// `prompt.question_block`'s option text: a non-empty description, else the label (`_` read as spaces in a single
/// choice; as it is in a multiple one).
fn optionText(a: std.mem.Allocator, label: []const u8, desc: std.json.Value, multiple: bool) ![]u8 {
    return switch (desc) {
        .string => |s| if (s.len > 0) try a.dupe(u8, s) else if (multiple) try a.dupe(u8, label) else try spaced(a, label),
        .null => if (multiple) try a.dupe(u8, label) else try spaced(a, label),
        else => error.D1ChoiceCriteria,
    };
}

fn spaced(a: std.mem.Allocator, label: []const u8) ![]u8 {
    const out = try a.dupe(u8, label);
    for (out) |*c| if (c.* == '_') {
        c.* = ' ';
    };
    return out;
}

/// A noul criterion as the prompt writes it: its text, or `None` when the key is absent.
fn criteriaText(a: std.mem.Allocator, v: ?std.json.Value) ![]u8 {
    const x = v orelse return a.dupe(u8, "None");
    return switch (x) {
        .string => |s| try a.dupe(u8, s),
        .null => try a.dupe(u8, "None"),
        else => error.D1NoulCriteria,
    };
}

/// One option's code in the prompt and the vocabulary id it reads.
pub const Alias = struct { code: []const u8, id: u32 };

/// The single-token lookup the prompt and readout need: a text's one token id, or null when it is not one token.
pub const Vocab = struct {
    ctx: *anyopaque,
    single_fn: *const fn (ctx: *anyopaque, text: []const u8) ?u32,

    pub fn single(self: Vocab, text: []const u8) ?u32 {
        return self.single_fn(self.ctx, text);
    }
};

/// A question's prompt plan: the codes its options are written with, each option's readout token group, and how
/// many answer slots read those groups (a multiple choice: one yes/no per option).
pub const Plan = struct {
    codes: []Alias = &.{},
    /// Codes allocated past the letters; `codes` may point into it.
    owned: [][]u8 = &.{},
    /// One group per option, in option order (a noul's are `[yes, no]`).
    groups: [][]u32 = &.{},
    slots: usize = 1,
    /// An estimate read on the tokenizer's own numbers, not on codes.
    numbers: bool = false,

    pub fn deinit(self: *Plan, a: std.mem.Allocator) void {
        a.free(self.codes);
        for (self.owned) |s| a.free(s);
        a.free(self.owned);
        for (self.groups) |g| a.free(g);
        a.free(self.groups);
    }
};

/// `prompt.state_block` for the default `json_only` style: a string as is, any other value as `json.dumps(indent=2)`.
pub fn stateBlock(a: std.mem.Allocator, state: std.json.Value) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    if (state == .string) {
        try out.appendSlice(a, state.string);
    } else {
        try json.pyJsonIndent(a, &out, state, false);
    }
    try out.appendSlice(a, "\n\n");
    return out.toOwnedSlice(a);
}

/// Everything before the question: BOS, the user turn and the state, ending at `QUESTION:`.
pub fn prefixText(a: std.mem.Allocator, state: std.json.Value) ![]u8 {
    const block = try stateBlock(a, state);
    defer a.free(block);
    return std.fmt.allocPrint(a, BOS ++ IM_START ++ "user\n{s}\nQUESTION:\n", .{block});
}

/// `prompt.aliases` + `prompt.readout_ids` (+ `question_slots` for the typed answers): codes and readout groups.
pub fn plan(a: std.mem.Allocator, vocab: Vocab, q: *const Question, v: Variant) !Plan {
    if (q.kind == .noul or q.multiple) {
        const yes = try singleIds(a, vocab, &.{ "yes", "Yes", "YES" });
        errdefer a.free(yes);
        const no = try singleIds(a, vocab, &.{ "no", "No", "NO" });
        errdefer a.free(no);
        if (yes.len == 0 or no.len == 0) return error.D1NoSingleToken;
        const groups = try a.alloc([]u32, 2);
        groups[0] = yes;
        groups[1] = no;
        return .{ .groups = groups, .slots = if (q.multiple) q.labels.len else 1 };
    }
    return switch (q.kind) {
        .score => .{ .groups = try digitGroups(a, vocab, q.labels.len) },
        .choice => try codePlan(a, vocab, q.labels, v.codes),
        .number => {
            if (v.numbers) if (try numberGroups(a, vocab, q.grid)) |g| return .{ .groups = g, .numbers = true };
            // `grid_question`: the bins on the digit readout up to 10 values, else on option codes.
            if (q.grid.size <= 10) return .{ .groups = try digitGroups(a, vocab, q.grid.size) };
            const keys = try a.alloc([]u8, q.grid.size);
            var made: usize = 0;
            defer {
                for (keys[0..made]) |k| a.free(k);
                a.free(keys);
            }
            for (keys) |*k| {
                k.* = try std.fmt.allocPrint(a, "{d}", .{made});
                made += 1;
            }
            return codePlan(a, vocab, keys, v.codes);
        },
        .noul => unreachable,
    };
}

/// A digit group per level, `0` .. `n - 1`.
fn digitGroups(a: std.mem.Allocator, vocab: Vocab, n: usize) ![][]u32 {
    const groups = try a.alloc([]u32, n);
    var done: usize = 0;
    errdefer {
        for (groups[0..done]) |g| a.free(g);
        a.free(groups);
    }
    for (groups, 0..) |*g, i| {
        var b: [8]u8 = undefined;
        g.* = try singleIds(a, vocab, &.{try std.fmt.bufPrint(&b, "{d}", .{i})});
        done += 1;
        if (g.len == 0) return error.D1NoSingleToken;
    }
    return groups;
}

/// `prompt.number_ids`: each grid value as the tokenizer writes it, plain and after a space; null when a value is no
/// integer or not one token.
fn numberGroups(a: std.mem.Allocator, vocab: Vocab, g: set.Grid) !?[][]u32 {
    const groups = try a.alloc([]u32, g.size);
    var done: usize = 0;
    errdefer {
        for (groups[0..done]) |x| a.free(x);
        a.free(groups);
    }
    for (groups, 0..) |*grp, i| {
        const x = g.value(i);
        const n = @round(x);
        if (@abs(n - x) > 1e-6 or @abs(n) > 1e15) break;
        var b1: [32]u8 = undefined;
        var b2: [33]u8 = undefined;
        const plain_n = try std.fmt.bufPrint(&b1, "{d}", .{@as(i64, @intFromFloat(n))});
        if (vocab.single(plain_n) == null) break;
        grp.* = try singleIds(a, vocab, &.{ plain_n, try std.fmt.bufPrint(&b2, " {s}", .{plain_n}) });
        done += 1;
    } else return groups;
    for (groups[0..done]) |x| a.free(x);
    a.free(groups);
    return null;
}

/// A choice's codes (`option_codes` in `scheme`, each aliased to one unused token) and their groups: the code and
/// its spaced form.
fn codePlan(a: std.mem.Allocator, vocab: Vocab, labels: []const []u8, scheme: u8) !Plan {
    var owned: std.ArrayList([]u8) = .empty;
    errdefer {
        for (owned.items) |s| a.free(s);
        owned.deinit(a);
    }
    const codes = try optionCodes(a, labels, &owned, scheme);
    defer a.free(codes);
    const aliases = try assignAliases(a, vocab, codes);
    errdefer a.free(aliases);
    const groups = try a.alloc([]u32, aliases.len);
    var n: usize = 0;
    errdefer {
        for (groups[0..n]) |g| a.free(g);
        a.free(groups);
    }
    for (aliases, groups) |al, *g| {
        const spaced_code = try std.fmt.allocPrint(a, " {s}", .{al.code});
        defer a.free(spaced_code);
        const extra = vocab.single(spaced_code);
        g.* = if (extra != null and extra.? != al.id)
            try a.dupe(u32, &.{ al.id, extra.? })
        else
            try a.dupe(u32, &.{al.id});
        n += 1;
    }
    return .{ .codes = aliases, .owned = try owned.toOwnedSlice(a), .groups = groups };
}

/// The distinct single-token ids of `texts`, in order (`prompt._ids`).
fn singleIds(a: std.mem.Allocator, vocab: Vocab, texts: []const []const u8) ![]u32 {
    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(a);
    for (texts) |t| {
        const id = vocab.single(t) orelse continue;
        if (std.mem.indexOfScalar(u32, out.items, id) == null) try out.append(a, id);
    }
    return out.toOwnedSlice(a);
}

/// `prompt.option_codes`: the labels themselves when each is one letter, else A..Z, else the scheme's codes: 00..
/// (1) or A..Z then AA, AB.. (2).
fn optionCodes(a: std.mem.Allocator, labels: []const []u8, owned: *std.ArrayList([]u8), scheme: u8) ![][]const u8 {
    var letters = true;
    for (labels) |l| {
        const t = std.mem.trim(u8, l, " \t\r\n");
        if (t.len != 1 or !std.ascii.isAlphabetic(t[0])) letters = false;
    }
    const out = try a.alloc([]const u8, labels.len);
    errdefer a.free(out);
    for (labels, out, 0..) |l, *code, i| {
        if (letters) {
            code.* = std.mem.trim(u8, l, " \t\r\n");
        } else if (labels.len <= 26 or (scheme == 2 and i < 26)) {
            code.* = FALLBACK_POOL[i];
        } else if (scheme == 2) {
            const j = i - 26;
            if (j >= 26 * 26) return error.D1NoAlias;
            code.* = FALLBACK_POOL[26 + 100 + 26 + 200 + j];
        } else {
            const s = try std.fmt.allocPrint(a, "{d:0>2}", .{i});
            try owned.append(a, s);
            code.* = s;
        }
    }
    return out;
}

/// `prompt.aliases`: each code's own single token, or the next pool code that is one unused token. The code
/// written in the prompt is the one that won, so a fallback is shown to the model as the code it read.
fn assignAliases(a: std.mem.Allocator, vocab: Vocab, codes: []const []const u8) ![]Alias {
    var used = std.AutoHashMap(u32, void).init(a);
    defer used.deinit();
    const out = try a.alloc(Alias, codes.len);
    errdefer a.free(out);
    for (codes, out) |code, *o| {
        o.* = (try takeAlias(vocab, &used, code)) orelse blk: {
            for (FALLBACK_POOL) |raw| if (try takeAlias(vocab, &used, raw)) |al| break :blk al;
            return error.D1NoAlias;
        };
    }
    return out;
}

fn takeAlias(vocab: Vocab, used: *std.AutoHashMap(u32, void), text: []const u8) !?Alias {
    const id = vocab.single(text) orelse return null;
    if (used.contains(id)) return null;
    try used.put(id, {});
    return .{ .code = text, .id = id };
}

/// `prompt.question_block`: the question as the model reads it, before the turn ends.
pub fn questionBlock(a: std.mem.Allocator, q: *const Question, p: *const Plan) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.appendSlice(a, q.instructions);
    switch (q.kind) {
        .choice => if (q.multiple) {
            try out.appendSlice(a, "\n\nOptions:\n");
            for (q.labels, q.texts, 0..) |label, text, i| {
                if (i > 0) try out.append(a, '\n');
                try json.pyJson(a, &out, .{ .string = label }, false);
                try out.print(a, ": {s}", .{text});
            }
            try out.appendSlice(a, "\n\nReply with yes or no for each option.");
        } else {
            try out.appendSlice(a, "\n\nOptions:\n");
            for (q.texts, p.codes, 0..) |text, al, i| {
                if (i > 0) try out.append(a, '\n');
                try out.print(a, "{s} {s}", .{ al.code, text });
            }
            try out.appendSlice(a, "\n\nReply with the option code only.");
        },
        .noul => {
            if (q.noul) |n| try out.print(a, "\nYes: {s}\nNo: {s}", .{ n[0], n[1] });
            try out.appendSlice(a, "\n\nReply with yes or no only.");
        },
        .score => {
            try out.appendSlice(a, "\n\n");
            for (q.labels, 0..) |name, i| {
                if (i > 0) try out.append(a, '\n');
                try out.print(a, "{d} {s}", .{ i, name });
            }
            try out.print(a, "\n\nReply with a single digit 0-{d} only.", .{q.labels.len - 1});
        },
        .number => {
            const g = q.grid;
            try out.appendSlice(a, "\n\nEstimate from ");
            try set.fmtG(a, &out, g.low);
            try out.appendSlice(a, " to ");
            try set.fmtG(a, &out, g.high);
            if (q.unit) |u| try out.print(a, " {s}", .{u});
            if (p.numbers) {
                try out.appendSlice(a, ", in steps of ");
                try set.fmtG(a, &out, g.step());
                try out.appendSlice(a, ". Reply with the number only.");
            } else {
                try out.print(a, " on {d} equally spaced values, step ", .{g.size});
                try set.fmtG(a, &out, g.step());
                var b: [8]u8 = undefined;
                const first = if (p.codes.len > 0) p.codes[0].code else "0";
                const last = if (p.codes.len > 0) p.codes[p.codes.len - 1].code else try std.fmt.bufPrint(&b, "{d}", .{g.size - 1});
                try out.print(a, ": {s} is ", .{first});
                try set.fmtG(a, &out, g.low);
                try out.print(a, ", {s} is ", .{last});
                try set.fmtG(a, &out, g.high);
                try out.appendSlice(a, ". Reply with the code only.");
            }
        },
    }
    return out.toOwnedSlice(a);
}

/// D1-3B's suffix: the question and the assistant header, up to the answer slot.
pub fn suffixText(a: std.mem.Allocator, q: *const Question, p: *const Plan) ![]u8 {
    const block = try questionBlock(a, q, p);
    defer a.free(block);
    return std.fmt.allocPrint(a, "{s}" ++ IM_END ++ "\n" ++ IM_START ++ "assistant\n", .{block});
}

/// Option probabilities: each group scores its best token's logit over `temperature`, then a softmax over the groups.
pub fn probabilities(a: std.mem.Allocator, logits: []const f32, groups: []const []const u32, temperature: f64) ![]f64 {
    const out = try a.alloc(f64, groups.len);
    errdefer a.free(out);
    var top: f64 = -std.math.inf(f64);
    for (groups, out) |g, *o| {
        var best: f64 = -std.math.inf(f64);
        for (g) |id| {
            if (id >= logits.len) return error.D1BadLogits;
            best = @max(best, @as(f64, logits[id]));
        }
        o.* = if (temperature == 1.0) best else best / temperature;
        top = @max(top, o.*);
    }
    var z: f64 = 0;
    for (out) |*o| {
        o.* = @exp(o.* - top);
        z += o.*;
    }
    for (out) |*o| o.* /= z;
    return out;
}

/// `api.answer` for every question, in request order: a noul's P(yes); a choice's pick, confidence and
/// probabilities; a multiple choice's chosen options and each P(yes) through the `multiple` table; a score's
/// expected level, confidence and legend; an estimate's median and 80% interval. `probs` holds a multiple choice's
/// P(yes) per option, every other question's distribution.
pub fn appendAnswers(a: std.mem.Allocator, out: *std.ArrayList(u8), qs: []const Question, probs: []const []f64, cal: *const set.Calibration) !void {
    try out.appendSlice(a, "{");
    for (qs, probs, 0..) |q, p, qi| {
        if (qi > 0) try out.append(a, ',');
        try json.wireString(a, out, q.id);
        try out.print(a, ":{{\"type\":\"{s}\"", .{@tagName(q.kind)});
        switch (q.kind) {
            .noul => {
                try out.appendSlice(a, ",\"noul\":");
                try appendProb(a, out, p[0]);
            },
            .choice => if (q.multiple) {
                for (p) |*x| x.* = cal.through("multiple", x.*);
                try out.appendSlice(a, ",\"choices\":[");
                var first = true;
                for (q.labels, p) |label, x| if (x >= 0.5) {
                    if (!first) try out.append(a, ',');
                    first = false;
                    try json.wireString(a, out, label);
                };
                try out.appendSlice(a, "],\"probabilities\":");
                try appendLabelled(a, out, q.labels, p);
            } else {
                const best = argmax(p);
                try out.appendSlice(a, ",\"choice\":");
                try json.wireString(a, out, q.labels[best]);
                try out.appendSlice(a, ",\"confidence\":");
                try appendProb(a, out, p[best]);
                try out.appendSlice(a, ",\"probabilities\":");
                try appendLabelled(a, out, q.labels, p);
            },
            .score => {
                var expected: f64 = 0;
                for (p, 0..) |v, j| expected += @as(f64, @floatFromInt(j)) * v;
                try out.appendSlice(a, ",\"score\":");
                try appendProb(a, out, expected);
                try out.appendSlice(a, ",\"confidence\":");
                try appendProb(a, out, p[argmax(p)]);
                try out.appendSlice(a, ",\"probabilities\":{");
                for (p, 0..) |v, j| {
                    if (j > 0) try out.append(a, ',');
                    try out.print(a, "\"{d}\":", .{j});
                    try appendProb(a, out, v);
                }
                try out.appendSlice(a, "},\"legend\":{");
                for (q.labels, 0..) |name, j| {
                    if (j > 0) try out.append(a, ',');
                    try out.print(a, "\"{d}\":", .{j});
                    try json.wireString(a, out, name);
                }
                try out.append(a, '}');
            },
            .number => {
                const r = q.grid.read(p, cal);
                try out.appendSlice(a, ",\"number\":");
                try appendGridValue(a, out, q.grid, r.median);
                try out.appendSlice(a, ",\"interval\":[");
                try appendGridValue(a, out, q.grid, r.p10);
                try out.append(a, ',');
                try appendGridValue(a, out, q.grid, r.p90);
                try out.appendSlice(a, "],\"unit\":");
                if (q.unit) |u| try json.wireString(a, out, u) else try out.appendSlice(a, "null");
            },
        }
        try out.append(a, '}');
    }
    try out.append(a, '}');
}

fn appendLabelled(a: std.mem.Allocator, out: *std.ArrayList(u8), labels: []const []u8, p: []const f64) !void {
    try out.append(a, '{');
    for (labels, p, 0..) |label, v, j| {
        if (j > 0) try out.append(a, ',');
        try json.wireString(a, out, label);
        try out.append(a, ':');
        try appendProb(a, out, v);
    }
    try out.append(a, '}');
}

/// A grid value as Python prints it: the last one is the request's own `high`.
fn appendGridValue(a: std.mem.Allocator, out: *std.ArrayList(u8), g: set.Grid, i: usize) !void {
    if (i + 1 == g.size and g.high_text.len > 0) return json.pyNumber(a, out, g.high_text);
    try json.pyFloat(a, out, g.value(i));
}

fn appendProb(a: std.mem.Allocator, out: *std.ArrayList(u8), x: f64) !void {
    try json.pyFloat(a, out, json.roundProb(x));
}

/// The first largest entry, as Python's `max(range(n), key=...)` picks it.
fn argmax(p: []const f64) usize {
    var best: usize = 0;
    for (p, 0..) |v, j| if (v > p[best]) {
        best = j;
    };
    return best;
}

pub const Engine = struct {
    allocator: std.mem.Allocator,
    stream: S,
    trunk: dtrunk.Trunk,
    /// The trunk's LM head (borrowed from the trunk); d1-2B's is its tied embedding.
    head: quant_abi.Weight,
    tok: tokenizer_mod.Tokenizer,
    variant: Variant,
    calibration: set.Calibration = .{},
    /// D1-3B's vision tower; d1-2B's belongs to its trunk.
    tower: ?pictures.Tower = null,

    /// A dir whose config.json names a d1 `D1Model`: D1-3B's bf16 LFM2.5-VL weights in the card's own layout, or a
    /// d1-2B / d1-Omni-2B pack (LFM3, set attention) in mlx-vlm's layout.
    pub fn load(io: std.Io, allocator: std.mem.Allocator, dir: []const u8, s: S) !*Engine {
        const cfg = try readConfig(io, allocator, dir);
        defer cfg.deinit();
        if (cfg.value.object.get("quantization_config") != null and cfg.value.object.get("quantization") == null) return error.D1Int8Unsupported;
        const variant = try variantOf(cfg.value.object);
        const self = try allocator.create(Engine);
        errdefer allocator.destroy(self);
        self.* = .{ .allocator = allocator, .stream = s, .trunk = undefined, .head = undefined, .tok = undefined, .variant = variant };
        // The trunk is bound here, never by the LM's served path; d1-2B's with its vision tower, never Omni's speech stack.
        self.trunk = (if (variant.set)
            dtrunk.Trunk.parse(io, allocator, dir, &.{&lfm3.table}, if (variant.vision) "{\"model_type\":\"lfm3_vl\"}" else "{\"model_type\":\"lfm3\"}")
        else
            dtrunk.Trunk.parse(io, allocator, dir, &.{&lfm2.table}, "{}")) catch |e| return if (e == error.TrunkUnsupported) error.D1UnsupportedBase else e;
        var loaded = false;
        errdefer self.trunk.close(loaded);
        const base = self.trunk.parsed.shell.model_type.slice();
        if (!std.mem.startsWith(u8, base, if (variant.set) "lfm3" else "lfm2")) return error.D1UnsupportedBase;
        self.tok = try tokenizer_mod.loadTokenizer(io, allocator, dir);
        errdefer self.tok.deinit();
        if (variant.set) self.calibration = try loadCalibration(io, allocator, dir);
        errdefer self.calibration.deinit();
        // The thread's default GPU stream, as the engine's own load takes.
        // d1-2B keeps the tower's weights, which the trunk's own load leaves out.
        const weights = if (variant.set) try weights_load.loadWeightsOpt(io, allocator, dir, .{ .vision = true }) else null;
        try self.trunk.load(io, allocator, dir, mlx.gpuStream(), weights);
        loaded = true;
        self.head = try self.trunk.weight(.head);
        if (!variant.set and variant.vision) {
            self.tower = try pictures.Tower.load(io, allocator, dir, cfg.value.object);
            self.variant.vision = self.tower != null;
        }
        return self;
    }

    pub fn deinit(self: *Engine) void {
        if (self.tower) |*t| t.deinit();
        self.trunk.close(true);
        self.tok.deinit();
        self.calibration.deinit();
        self.allocator.destroy(self);
    }

    /// `x` through the trunk's LM head as the engine's shell projects a draft row (`lmHeadProject`): a dense head
    /// through a transposed view, a quantized one at its own per-weight parameters.
    pub fn headLogits(self: *const Engine, x: A) !A {
        const s = self.trunk.s;
        const w: A = .{ .ctx = self.head.w.ctx };
        const sc: A = .{ .ctx = self.head.scales.ctx };
        if (sc.ctx == null) {
            const wt = try array.transposeBf16Weight(w, s);
            defer free(wt);
            var out = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_matmul(&out, x, wt, s));
            return out;
        }
        if (fp8_rows.isRowScaledFp8(w, sc)) return fp8_rows.fp8Linear(x, w, sc, s);
        const q = self.trunk.parsed.shell.quant;
        const base: params.QuantParams = .{ .bits = q.bits, .group_size = q.group_size, .mode = std.meta.stringToEnum(params.QuantMode, @tagName(q.mode)) orelse .affine };
        const qp = params.computeQuantParams(base, w, sc, array.lastDim(x));
        return qmatmulBits(x, w, sc, .{ .ctx = self.head.biases.ctx }, qp.bits, qp.group_size, qp.mode, s);
    }

    pub fn parseQuestions(self: *const Engine, a: std.mem.Allocator, questions: std.json.Value, max_questions: usize) !Questions {
        var qs = try Questions.init(a, questions, max_questions);
        errdefer qs.deinit(a);
        // D1-3B's package reads noul, choice and score only.
        if (!self.variant.set) for (qs.qs) |q| if (q.typed()) return error.D1TypeUnserved;
        return qs;
    }

    /// The response JSON for one request: `{"model", "answers", "usage"}`.
    pub fn predict(self: *Engine, a: std.mem.Allocator, model_id: []const u8, state: std.json.Value, questions: *const Questions, images: []const Image, max_input_tokens: usize) ![]u8 {
        var tv: TokVocab = .{ .tok = &self.tok, .a = a };
        const vocab: Vocab = .{ .ctx = &tv, .single_fn = TokVocab.single };
        const n = questions.qs.len;
        const plans = try a.alloc(Plan, n);
        var planned: usize = 0;
        defer {
            for (plans[0..planned]) |*p| p.deinit(a);
            a.free(plans);
        }
        for (questions.qs, plans) |*q, *p| {
            p.* = try plan(a, vocab, q, self.variant);
            planned += 1;
        }
        const probs = try a.alloc([]f64, n);
        var done: usize = 0;
        defer {
            for (probs[0..done]) |p| a.free(p);
            a.free(probs);
        }
        const input_tokens = if (self.variant.set)
            try self.readSet(a, state, questions.qs, plans, probs, &done, images, max_input_tokens)
        else
            try self.readBranches(a, state, questions.qs, plans, probs, &done, images, max_input_tokens);

        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        try out.appendSlice(a, "{\"model\":");
        try json.wireString(a, &out, model_id);
        try out.appendSlice(a, ",\"answers\":");
        try appendAnswers(a, &out, questions.qs, probs, &self.calibration);
        try out.print(a, ",\"usage\":{{\"input_tokens\":{d},\"output_tokens\":0}}}}", .{input_tokens});
        return out.toOwnedSlice(a);
    }

    /// D1-3B: the pictures and the state once, then each question from their snapshot, read at its branch's last row.
    fn readBranches(self: *Engine, a: std.mem.Allocator, state: std.json.Value, qs: []const Question, plans: []const Plan, probs: [][]f64, done: *usize, images: []const Image, max_input_tokens: usize) !usize {
        var media_rows: usize = 0;
        const prefix = if (images.len == 0) try prefixText(a, state) else try self.picturePrefix(a, state, images, &media_rows);
        defer a.free(prefix);
        const prefix_ids = try self.tok.encode(a, prefix);
        defer a.free(prefix_ids);
        const suffixes = try a.alloc([]u32, qs.len);
        var encoded: usize = 0;
        defer {
            for (suffixes[0..encoded]) |s| a.free(s);
            a.free(suffixes);
        }
        var input_tokens = prefix_ids.len;
        for (qs, plans, suffixes) |*q, *p, *sfx| {
            const text = try suffixText(a, q, p);
            defer a.free(text);
            sfx.* = try self.tok.encode(a, text);
            encoded += 1;
            input_tokens += sfx.len;
            if (input_tokens > max_input_tokens) return tooManyTokens(images);
        }
        const media: A = if (images.len == 0) .{ .ctx = null } else try self.tower.?.encode(a, images);
        defer if (media.ctx != null) free(media);
        // One row per placeholder, or the splice would misplace them.
        if (media.ctx != null and (mlx.getShape(media)[1] != media_rows or
            std.mem.count(u32, prefix_ids, &.{self.trunk.parsed.placeholder_ids.image}) != media_rows)) return error.D1VisionFailed;
        var emit: ReadoutEmit = .{ .eng = self, .a = a, .plans = plans, .probs = probs, .done = done };
        const branches = try a.alloc([]const u32, qs.len);
        defer a.free(branches);
        for (suffixes, branches) |s, *b| b.* = s;
        try dtrunk.scoreBranches(a, &self.trunk, prefix_ids, media, branches, &emit, ReadoutEmit.run);
        return input_tokens;
    }

    /// `prefixText` with the pictures' markup at the head of the user turn. A null state is the pictures alone, with no
    /// header (`prompt.prefix_text`). `rows`: the placeholders the markup holds; the caller's own stay text.
    fn picturePrefix(self: *Engine, a: std.mem.Allocator, state: std.json.Value, images: []const Image, rows: *usize) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        try out.appendSlice(a, BOS ++ IM_START ++ "user\n");
        for (images) |im| rows.* += try self.tower.?.markup(a, &out, im.w, im.h);
        if (state != .null) {
            const block = try stateBlock(a, state);
            defer a.free(block);
            const plain = try std.mem.replaceOwned(u8, a, block, pictures.PLACEHOLDER, "<\u{200b}image>");
            defer a.free(plain);
            try out.print(a, "{s}\nQUESTION:\n", .{plain});
        }
        return out.toOwnedSlice(a);
    }

    /// d1-2B (`SystemOne.run` for one request): the state and up to `set_size` questions a row (`pack_set`), each
    /// question read at its slots, untyped ones through the calibration's temperature.
    fn readSet(self: *Engine, a: std.mem.Allocator, state: std.json.Value, qs: []const Question, plans: []const Plan, probs: [][]f64, done: *usize, images: []const Image, max_input_tokens: usize) !usize {
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const ar = arena.allocator();
        // The pictures' rows, encoded once for every row; their markup heads the user turn (`media.Reader`).
        var markup: std.ArrayList(u8) = .empty;
        const media = try self.encodeImages(ar, images, &markup);
        defer if (media.ctx != null) free(media);
        // `prefix_text` and `question_header`: a null state is media alone, no header.
        const has_state = state != .null;
        const header: []const u8 = if (has_state) "QUESTION:\n" else "";
        const prefix = if (has_state)
            try std.fmt.allocPrint(ar, BOS ++ IM_START ++ "user\n{s}{s}\n{s}", .{ markup.items, try set.plain(ar, &self.tok, try stateBlock(ar, state)), header })
        else
            try std.fmt.allocPrint(ar, BOS ++ IM_START ++ "user\n{s}", .{markup.items});
        const suffixes = try ar.alloc([]const u8, qs.len);
        const offsets = try ar.alloc([]const i32, qs.len);
        for (qs, plans, suffixes, offsets) |*q, *p, *sfx, *off| {
            const body = try set.plain(ar, &self.tok, try questionBlock(ar, q, p));
            var text: std.ArrayList(u8) = .empty;
            try text.print(ar, "{s}" ++ IM_END ++ "\n" ++ IM_START ++ "assistant\n" ++ LEAD, .{body});
            if (!q.multiple) {
                sfx.* = text.items;
                off.* = &.{0};
                continue;
            }
            // `marked_suffix`: each option's JSON name and a colon, one line each; its slot is the colon's token.
            const ends = try ar.alloc(usize, q.labels.len);
            for (q.labels, ends, 0..) |label, *end, i| {
                if (i > 0) try text.append(ar, '\n');
                var name: std.ArrayList(u8) = .empty;
                try json.pyJson(ar, &name, .{ .string = label }, false);
                try text.appendSlice(ar, try set.plain(ar, &self.tok, name.items));
                try text.append(ar, ':');
                end.* = text.items.len;
            }
            sfx.* = text.items;
            off.* = try set.markerSlots(ar, &self.tok, text.items, ends);
        }

        var input_tokens: usize = 0;
        var k: usize = 0;
        while (k < qs.len) : (k += self.variant.set_size) {
            const group = @min(self.variant.set_size, qs.len - k);
            var ids: std.ArrayList(u32) = .empty;
            var groups: std.ArrayList(i32) = .empty;
            var slots: std.ArrayList(i32) = .empty;
            // The state and the first question are one string; each further question its own, after the header.
            for (0..group) |j| {
                const text = if (j == 0) try std.mem.concat(ar, u8, &.{ prefix, suffixes[k] }) else try std.mem.concat(ar, u8, &.{ header, suffixes[k + j] });
                const own = try self.tok.encode(ar, text);
                var state_len: usize = 0;
                if (j == 0) {
                    const tail = try self.tok.encode(ar, suffixes[k]);
                    if (tail.len > own.len) return error.D1SlotMarker;
                    state_len = own.len - tail.len;
                }
                try ids.appendSlice(ar, own);
                for (0..own.len) |t| try groups.append(ar, if (t < state_len) -1 else @intCast(j + 1));
                const question_len: i32 = @intCast(own.len - state_len);
                const end: i32 = @intCast(ids.items.len - 1);
                for (offsets[k + j]) |o| {
                    if (o > 0 or o <= -question_len) return error.D1SlotMarker;
                    try slots.append(ar, end + o);
                }
            }
            input_tokens += ids.items.len;
            if (input_tokens > max_input_tokens) return tooManyTokens(images);

            const h = try set.forwardRow(ar, &self.trunk, ids.items, groups.items, media);
            defer free(h);
            const logits = try self.slotLogits(ar, h, slots.items);
            const vocab_n = logits.len / slots.items.len;
            var at: usize = 0;
            for (k..k + group) |qi| {
                const q = &qs[qi];
                const p = &plans[qi];
                var bb: [32]u8 = undefined;
                const t = if (q.typed()) 1.0 else self.calibration.temperature(questionBucket(&bb, q));
                if (q.multiple) {
                    const yes = try a.alloc(f64, p.slots);
                    errdefer a.free(yes);
                    for (yes) |*y| {
                        const dist = try probabilities(ar, logits[at * vocab_n ..][0..vocab_n], p.groups, t);
                        y.* = dist[0];
                        at += 1;
                    }
                    probs[qi] = yes;
                } else {
                    probs[qi] = try probabilities(a, logits[at * vocab_n ..][0..vocab_n], p.groups, t);
                    at += 1;
                }
                done.* = qi + 1;
            }
        }
        return input_tokens;
    }

    /// Each picture through the trunk's tower (lfm3's processor and encoder): their rows `[1, n, hidden]` in order
    /// (none without pictures), and `<|vision_start|>`, a placeholder per row and `<|vision_end|>` each into `markup`.
    fn encodeImages(self: *Engine, a: std.mem.Allocator, images: []const Image, markup: *std.ArrayList(u8)) !A {
        if (images.len == 0) return .{ .ctx = null };
        const hooks = self.trunk.table.media orelse return error.D1TextOnly;
        const parts = try a.alloc(A, images.len);
        var made: usize = 0;
        defer for (parts[0..made]) |p| free(p);
        for (images, parts) |im, *part| {
            const in: abi.MediaInput = .{ .kind = .image, .rgb = .of(im.rgb), .width = im.w, .height = im.h, .frames = 1 };
            var item: abi.MediaItem = .{};
            const budget: u64 = if (self.variant.vision_max_pixels > 0) self.variant.vision_max_pixels else std.math.maxInt(u32);
            if (!hooks.prepare(&self.trunk.parsed, &in, budget, &item).isOk()) return error.D1BadImages;
            defer if (item.pixels.ctx != null) free(.{ .ctx = item.pixels.ctx });
            var out: abi.Array = .{};
            if (!hooks.tower(self.trunk.model, &item, &out).isOk() or out.ctx == null) return error.D1VisionFailed;
            const rows: A = .{ .ctx = out.ctx };
            defer free(rows);
            part.* = try dtrunk.reshape(rows, &.{ 1, @intCast(item.rows), -1 }, self.trunk.s);
            made += 1;
            try markup.appendSlice(a, "<|vision_start|>");
            for (0..item.rows) |_| try markup.appendSlice(a, "<|image|>");
            try markup.appendSlice(a, "<|vision_end|>");
        }
        const vec = mlx.mlx_vector_array_new_data(parts.ptr, parts.len);
        defer _ = mlx.mlx_vector_array_free(vec);
        var cat = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_concatenate_axis(&cat, vec, 1, self.trunk.s));
        return cat;
    }

    /// The f32 logits `[slots, vocab]` of `h`'s rows at `slots`, through the tied head.
    fn slotLogits(self: *Engine, a: std.mem.Allocator, h: A, slots: []const i32) ![]f32 {
        const s = self.trunk.s;
        const index_shape = [_]c_int{@intCast(slots.len)};
        const index = mlx.mlx_array_new_data(slots.ptr, &index_shape, 1, .int32);
        defer free(index);
        const rows = try dtrunk.take(h, index, 1, s);
        defer free(rows);
        const logits = try self.headLogits(rows);
        defer free(logits);
        const f = try dtrunk.astype(logits, .float32, s);
        defer free(f);
        const flat = try dtrunk.reshape(f, &[_]c_int{-1}, s);
        defer free(flat);
        try mlx.check(mlx.mlx_array_eval(flat));
        const raw = mlx.mlx_array_data_float32(flat) orelse return error.MlxError;
        return a.dupe(f32, raw[0..@intCast(mlx.getShape(flat)[0])]);
    }

    /// Logits at the last row of `h` `[1, L, H]`, through the trunk's own LM head.
    fn lastLogits(self: *Engine, a: std.mem.Allocator, h: A) ![]f32 {
        return self.slotLogits(a, h, &.{@intCast(mlx.getShape(h)[1] - 1)});
    }

    /// Each question's probabilities, from its branch's last hidden row.
    const ReadoutEmit = struct {
        eng: *Engine,
        a: std.mem.Allocator,
        plans: []const Plan,
        probs: [][]f64,
        done: *usize,

        fn run(self: *ReadoutEmit, i: usize, h: A) !void {
            const logits = try self.eng.lastLogits(self.a, h);
            defer self.a.free(logits);
            self.probs[i] = try probabilities(self.a, logits, self.plans[i].groups, 1.0);
            self.done.* += 1;
        }
    };
};

/// `calibration.question_bucket` of an untyped question.
fn questionBucket(buf: []u8, q: *const Question) []const u8 {
    return switch (q.kind) {
        .noul => set.bucket(buf, .noul, 2),
        .score => set.bucket(buf, .score, q.labels.len),
        else => set.bucket(buf, .choice, q.labels.len),
    };
}

/// The checkpoint's d1 keys (`D1Config`): `modeling_d1_lfm3_*` packs read set attention, refused by name otherwise.
fn variantOf(cfg: std.json.ObjectMap) !Variant {
    const map = cfg.get("auto_map") orelse return .{};
    if (map != .object) return .{};
    const cls = map.object.get("AutoModel") orelse return .{};
    if (cls != .string or std.mem.eql(u8, cls.string, "modeling_d1.D1Model")) {
        const vc = cfg.get("vision_config") orelse return .{};
        return .{ .vision = vc == .object };
    }
    const attention = cfg.get("d1_attention");
    if (attention == null or attention.? != .string or !std.mem.eql(u8, attention.?.string, "set")) return error.D1UnsupportedAttention;
    var v: Variant = .{ .set = true, .vision = cfg.get("vision_config") != null };
    if (cfg.get("d1_set_size")) |x| if (x == .integer) {
        if (x.integer < 2 or x.integer > 128) return error.D1UnsupportedAttention;
        v.set_size = @intCast(x.integer);
    };
    if (cfg.get("d1_codes")) |x| if (x == .integer) {
        v.codes = if (x.integer == 2) 2 else 1;
    };
    if (cfg.get("d1_numbers")) |x| v.numbers = x == .bool and x.bool;
    if (cfg.get("d1_vision_max_pixels")) |x| if (x == .integer and x.integer > 0) {
        v.vision_max_pixels = @intCast(@min(x.integer, std.math.maxInt(u32)));
    };
    return v;
}

fn readConfig(io: std.Io, allocator: std.mem.Allocator, dir: []const u8) !std.json.Parsed(std.json.Value) {
    var d = try std.Io.Dir.openDirAbsolute(io, dir, .{});
    defer d.close(io);
    const bytes = try d.readFileAlloc(io, "config.json", allocator, .limited(1 << 20));
    defer allocator.free(bytes);
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, bytes, .{});
    if (parsed.value != .object) {
        parsed.deinit();
        return error.D1UnsupportedBase;
    }
    return parsed;
}

/// `calibration.json` beside the weights, else temperature 1 and no tables.
fn loadCalibration(io: std.Io, allocator: std.mem.Allocator, dir: []const u8) !set.Calibration {
    var d = try std.Io.Dir.openDirAbsolute(io, dir, .{});
    defer d.close(io);
    const bytes = d.readFileAlloc(io, "calibration.json", allocator, .limited(4 << 20)) catch |e| return if (e == error.FileNotFound) .{} else e;
    defer allocator.free(bytes);
    return set.Calibration.parse(allocator, bytes);
}

/// Token lookups through the engine's tokenizer: a text is single when it encodes to exactly one id.
const TokVocab = struct {
    tok: *const tokenizer_mod.Tokenizer,
    a: std.mem.Allocator,

    fn single(ctx: *anyopaque, text: []const u8) ?u32 {
        const self: *TokVocab = @ptrCast(@alignCast(ctx));
        const ids = self.tok.encode(self.a, text) catch return null;
        defer self.a.free(ids);
        return if (ids.len == 1) ids[0] else null;
    }
};

/// The message for a 400 this file raises, or null for the generic ones the server words itself.
pub fn errorMessage(err: anyerror) ?[]const u8 {
    return switch (err) {
        error.D1BadImages => "\"images\" must be an array of up to 16 base64 or data-URI pictures (PNG, JPEG, GIF, BMP)",
        error.D1ImageTooThin => "a picture is more than 200 times longer than it is wide",
        error.D1ImageTooLarge => "a picture is over 64 megapixels; send it smaller",
        error.D1ImagesTooLarge => "the request's pictures total over 128 megapixels; send fewer or smaller ones",
        error.D1TextOnly => "this d1 pack has no vision tower: it reads text only",
        error.D1NoVideoAudio => "d1 does not read video or audio yet",
        error.D1ImageUrlUnsupported => "an image URL is not fetched; send the picture as base64 or a data URI",
        error.D1VisionFailed => "the vision tower failed on a picture",
        error.D1NoQuestions => "\"questions\" must be a non-empty object",
        error.D1BadQuestion => "each question must be an object",
        error.D1BadType => "\"type\" must be one of: choice, score, noul, number",
        error.D1TypeUnserved => "text, date, box and boxes questions, and a number read without a \"range\", are not served yet; d1-3B serves noul, choice and score",
        error.D1BadInstructions => "\"instructions\" must be a non-empty string",
        error.D1NoulCriteria => "noul \"criteria\" must be an object with \"true\" and \"false\" strings",
        error.D1ChoiceCriteria => "choice \"criteria\" must be an object of labels or a list of unique labels",
        error.D1ScoreCriteria => "score \"criteria\" must be a list of 2 to 10 levels",
        error.D1BadMultiple => "\"multiple\" belongs to a choice",
        error.D1BadRange => "an estimate is {\"type\": \"number\", \"range\": [low, high]} with low < high and an optional \"step\" above 0 that divides the range",
        error.D1Int8Unsupported => "this d1 pack is int8 (torchao); serve the bf16 or the MLX pack",
        error.D1UnsupportedBase => "this d1 checkpoint is not an LFM2 or LFM3 trunk",
        error.D1UnsupportedAttention => "this d1 checkpoint does not read set attention (d1_attention: set, d1_set_size 2 to 128)",
        error.D1NoSingleToken => "the tokenizer has no single-token digit, yes/no or option code for this question",
        error.D1NoAlias => "too many options for the option codes",
        error.D1SlotMarker => "a multiple choice's option names do not tokenize to a slot each",
        else => null,
    };
}

// ── tests ──

const fake_table = [_]struct { text: []const u8, id: u32 }{
    .{ .text = "A", .id = 10 },
    .{ .text = " A", .id = 20 },
    .{ .text = "C", .id = 12 },
    .{ .text = "0", .id = 30 },
    .{ .text = "1", .id = 31 },
    .{ .text = "2", .id = 32 },
    .{ .text = " 0", .id = 33 },
    .{ .text = "10", .id = 34 },
    .{ .text = "yes", .id = 40 },
    .{ .text = "no", .id = 41 },
    .{ .text = "Yes", .id = 42 },
};

fn fakeSingle(_: *anyopaque, text: []const u8) ?u32 {
    for (fake_table) |e| if (std.mem.eql(u8, e.text, text)) return e.id;
    return null;
}

fn fakeVocab(dummy: *u8) Vocab {
    return .{ .ctx = dummy, .single_fn = fakeSingle };
}

const d1_2b: Variant = .{ .set = true, .set_size = 16, .codes = 2, .numbers = true };

test "d1 state block: a string as is, any other value as json.dumps(indent=2)" {
    const a = testing.allocator;
    const s = try json.parseRequestJson(a, "\"Refund me now\"");
    defer s.deinit();
    const text = try stateBlock(a, s.value);
    defer a.free(text);
    try testing.expectEqualStrings("Refund me now\n\n", text);

    const obj = try json.parseRequestJson(a, "{\"ticket\":{\"id\":7,\"tags\":[\"a\",\"b\"]},\"empty\":{}}");
    defer obj.deinit();
    const block = try stateBlock(a, obj.value);
    defer a.free(block);
    try testing.expectEqualStrings(
        "{\n  \"ticket\": {\n    \"id\": 7,\n    \"tags\": [\n      \"a\",\n      \"b\"\n    ]\n  },\n  \"empty\": {}\n}\n\n",
        block,
    );
}

test "d1 prefix: BOS, the user turn, the state, then QUESTION:" {
    const a = testing.allocator;
    const s = try json.parseRequestJson(a, "\"Order 42 never arrived\"");
    defer s.deinit();
    const text = try prefixText(a, s.value);
    defer a.free(text);
    try testing.expectEqualStrings("<|startoftext|><|im_start|>user\nOrder 42 never arrived\n\n\nQUESTION:\n", text);
}

test "d1 plan: letters for labels, a readout group of the letter and its spaced form" {
    const a = testing.allocator;
    var dummy: u8 = 0;
    const req = try json.parseRequestJson(a, "{\"team\":{\"type\":\"choice\",\"instructions\":\"Which team?\",\"criteria\":{\"billing\":\"Payments\",\"sales\":null}}}");
    defer req.deinit();
    var qs = try Questions.init(a, req.value, 8);
    defer qs.deinit(a);
    var p = try plan(a, fakeVocab(&dummy), &qs.qs[0], .{});
    defer p.deinit(a);
    try testing.expectEqualStrings("A", p.codes[0].code);
    try testing.expectEqual(@as(u32, 10), p.codes[0].id);
    try testing.expectEqualSlices(u32, &.{ 10, 20 }, p.groups[0]);
    try testing.expectEqual(@as(u32, 12), p.codes[1].id); // "B" is no vocabulary entry: the pool's next single token
    try testing.expectEqualStrings("C", p.codes[1].code);
}

test "d1 question text: choice options, noul criteria with None, score levels, then the header" {
    const a = testing.allocator;
    var dummy: u8 = 0;
    const req = try json.parseRequestJson(a,
        \\{"team":{"type":"choice","instructions":"Which team?","criteria":{"billing":"Payments, refunds","not_urgent":null}},
        \\ "churn":{"type":"noul","instructions":"Does the customer threaten to cancel?","criteria":{"true":"explicit threat"}},
        \\ "urgency":{"type":"score","instructions":"How urgent is this?","criteria":["not urgent","soon","blocking"]}}
    );
    defer req.deinit();
    var qs = try Questions.init(a, req.value, 8);
    defer qs.deinit(a);
    var p0 = try plan(a, fakeVocab(&dummy), &qs.qs[0], .{});
    defer p0.deinit(a);
    const choice = try suffixText(a, &qs.qs[0], &p0);
    defer a.free(choice);
    try testing.expectEqualStrings(
        "Which team?\n\nOptions:\nA Payments, refunds\nC not urgent\n\nReply with the option code only.<|im_end|>\n<|im_start|>assistant\n",
        choice,
    );
    var p1 = try plan(a, fakeVocab(&dummy), &qs.qs[1], .{});
    defer p1.deinit(a);
    const noul = try suffixText(a, &qs.qs[1], &p1);
    defer a.free(noul);
    try testing.expectEqualStrings(
        "Does the customer threaten to cancel?\nYes: explicit threat\nNo: None\n\nReply with yes or no only.<|im_end|>\n<|im_start|>assistant\n",
        noul,
    );
    var p2 = try plan(a, fakeVocab(&dummy), &qs.qs[2], .{});
    defer p2.deinit(a);
    const score = try suffixText(a, &qs.qs[2], &p2);
    defer a.free(score);
    try testing.expectEqualStrings(
        "How urgent is this?\n\n0 not urgent\n1 soon\n2 blocking\n\nReply with a single digit 0-2 only.<|im_end|>\n<|im_start|>assistant\n",
        score,
    );
    // The noul readout is [yes, no]: the surface forms that are one token each, duplicates dropped.
    try testing.expectEqualSlices(u32, &.{ 40, 42 }, p1.groups[0]);
    try testing.expectEqualSlices(u32, &.{41}, p1.groups[1]);
    try testing.expectEqualSlices(u32, &.{30}, p2.groups[0]);
    try testing.expectEqualSlices(u32, &.{32}, p2.groups[2]);
}

test "d1 option codes: past 26, scheme 1 writes 00.., scheme 2 AA.." {
    const a = testing.allocator;
    var labels: [28][]u8 = undefined;
    var bufs: [28][4]u8 = undefined;
    for (&labels, &bufs, 0..) |*l, *b, i| l.* = try std.fmt.bufPrint(b, "o{d}", .{i});
    for ([_]u8{ 1, 2 }, [_][2][]const u8{ .{ "00", "27" }, .{ "A", "AB" } }) |scheme, want| {
        var owned: std.ArrayList([]u8) = .empty;
        defer {
            for (owned.items) |s| a.free(s);
            owned.deinit(a);
        }
        const codes = try optionCodes(a, &labels, &owned, scheme);
        defer a.free(codes);
        try testing.expectEqualStrings(want[0], codes[0]);
        try testing.expectEqualStrings(want[1], codes[27]);
    }
}

test "d1 multiple choice: one yes/no slot per option, its names as JSON lines" {
    const a = testing.allocator;
    var dummy: u8 = 0;
    const req = try json.parseRequestJson(a,
        \\{"tags":{"type":"choice","multiple":true,"instructions":"Which apply?","criteria":{"late_delivery":null,"refund":"Wants money back"}}}
    );
    defer req.deinit();
    var qs = try Questions.init(a, req.value, 8);
    defer qs.deinit(a);
    var p = try plan(a, fakeVocab(&dummy), &qs.qs[0], d1_2b);
    defer p.deinit(a);
    try testing.expectEqual(@as(usize, 2), p.slots);
    try testing.expectEqualSlices(u32, &.{ 40, 42 }, p.groups[0]);
    const block = try questionBlock(a, &qs.qs[0], &p);
    defer a.free(block);
    try testing.expectEqualStrings(
        "Which apply?\n\nOptions:\n\"late_delivery\": late_delivery\n\"refund\": Wants money back\n\nReply with yes or no for each option.",
        block,
    );
    // D1-3B's package reads noul, choice and score only; "multiple" belongs to a choice.
    const bad = try json.parseRequestJson(a, "{\"u\":{\"type\":\"noul\",\"multiple\":true,\"instructions\":\"x\"}}");
    defer bad.deinit();
    try testing.expectError(error.D1BadMultiple, Questions.init(a, bad.value, 8));
}

test "d1 estimate: a grid on number tokens where every value is one, else on digits or codes" {
    const a = testing.allocator;
    var dummy: u8 = 0;
    const req = try json.parseRequestJson(a,
        \\{"n":{"type":"number","instructions":"How many?","range":[0,2],"step":1,"unit":"boxes"},
        \\ "f":{"type":"number","instructions":"Share?","range":[0,1],"step":0.5}}
    );
    defer req.deinit();
    var qs = try Questions.init(a, req.value, 8);
    defer qs.deinit(a);
    try testing.expectEqual(@as(u32, 3), qs.qs[0].grid.size);
    var p0 = try plan(a, fakeVocab(&dummy), &qs.qs[0], d1_2b);
    defer p0.deinit(a);
    try testing.expect(p0.numbers);
    try testing.expectEqualSlices(u32, &.{ 30, 33 }, p0.groups[0]);
    const b0 = try questionBlock(a, &qs.qs[0], &p0);
    defer a.free(b0);
    try testing.expectEqualStrings("How many?\n\nEstimate from 0 to 2 boxes, in steps of 1. Reply with the number only.", b0);
    // 0.5 is no integer: the three bins read digits.
    var p1 = try plan(a, fakeVocab(&dummy), &qs.qs[1], d1_2b);
    defer p1.deinit(a);
    try testing.expect(!p1.numbers);
    try testing.expectEqual(@as(usize, 3), p1.groups.len);
    const b1 = try questionBlock(a, &qs.qs[1], &p1);
    defer a.free(b1);
    try testing.expectEqualStrings("Share?\n\nEstimate from 0 to 1 on 3 equally spaced values, step 0.5: 0 is 0, 2 is 1. Reply with the code only.", b1);
    // A number read (no range) and the other typed reads are refused by name.
    for ([_][]const u8{ "{\"u\":{\"type\":\"number\",\"instructions\":\"x\"}}", "{\"u\":{\"type\":\"box\",\"instructions\":\"x\"}}" }) |body| {
        const r = try json.parseRequestJson(a, body);
        defer r.deinit();
        try testing.expectError(error.D1TypeUnserved, Questions.init(a, r.value, 8));
    }
    const bad = try json.parseRequestJson(a, "{\"u\":{\"type\":\"number\",\"instructions\":\"x\",\"range\":[0,1],\"step\":0.3}}");
    defer bad.deinit();
    try testing.expectError(error.D1BadRange, Questions.init(a, bad.value, 8));
}

test "d1 readout: a softmax over each group's best logit, over the temperature" {
    const a = testing.allocator;
    const logits = [_]f32{ 0, 1, 2, 3, 0.5, -1 };
    const groups = [_][]const u32{ &.{ 2, 3 }, &.{4}, &.{ 5, 1 } };
    const probs = try probabilities(a, &logits, &groups, 1.0);
    defer a.free(probs);
    // Group scores 3, 0.5, 1: softmax -> e^0, e^-2.5, e^-2 over their sum.
    const z = 1.0 + @exp(@as(f64, -2.5)) + @exp(@as(f64, -2.0));
    try testing.expectApproxEqAbs(1.0 / z, probs[0], 1e-9);
    try testing.expectApproxEqAbs(@exp(@as(f64, -2.5)) / z, probs[1], 1e-9);
    try testing.expectApproxEqAbs(@exp(@as(f64, -2.0)) / z, probs[2], 1e-9);
    const warm = try probabilities(a, &logits, &groups, 2.0);
    defer a.free(warm);
    const zw = 1.0 + @exp(@as(f64, -1.25)) + @exp(@as(f64, -1.0));
    try testing.expectApproxEqAbs(1.0 / zw, warm[0], 1e-9);
}

test "d1 answers: noul is P(yes); choice and score confidence is the chosen probability; typed answers" {
    const a = testing.allocator;
    const req = try json.parseRequestJson(a,
        \\{"churn":{"type":"noul","instructions":"Cancel?"},
        \\ "team":{"type":"choice","instructions":"Which?","criteria":["billing","sales"]},
        \\ "urgency":{"type":"score","instructions":"How?","criteria":["not urgent","soon","blocking"]},
        \\ "tags":{"type":"choice","multiple":true,"instructions":"Which?","criteria":["late","refund"]},
        \\ "n":{"type":"number","instructions":"How many?","range":[0,4],"step":1}}
    );
    defer req.deinit();
    var qs = try Questions.init(a, req.value, 8);
    defer qs.deinit(a);
    var p0 = [_]f64{ 0.8, 0.2 };
    var p1 = [_]f64{ 0.7, 0.3 };
    var p2 = [_]f64{ 0.0, 0.5, 0.5 };
    var p3 = [_]f64{ 0.9, 0.1 };
    var p4 = [_]f64{ 0.05, 0.1, 0.6, 0.2, 0.05 };
    var probs = [_][]f64{ &p0, &p1, &p2, &p3, &p4 };
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    const none: set.Calibration = .{};
    try appendAnswers(a, &out, qs.qs, &probs, &none);
    try testing.expectEqualStrings(
        "{\"churn\":{\"type\":\"noul\",\"noul\":0.8}," ++
            "\"team\":{\"type\":\"choice\",\"choice\":\"billing\",\"confidence\":0.7,\"probabilities\":{\"billing\":0.7,\"sales\":0.3}}," ++
            "\"urgency\":{\"type\":\"score\",\"score\":1.5,\"confidence\":0.5,\"probabilities\":{\"0\":0.0,\"1\":0.5,\"2\":0.5},\"legend\":{\"0\":\"not urgent\",\"1\":\"soon\",\"2\":\"blocking\"}}," ++
            "\"tags\":{\"type\":\"choice\",\"choices\":[\"late\"],\"probabilities\":{\"late\":0.9,\"refund\":0.1}}," ++
            "\"n\":{\"type\":\"number\",\"number\":2.0,\"interval\":[1.0,3.0],\"unit\":null}}",
        out.items,
    );
}

test "d1 questions: a score needs 2 to 10 levels, a noul's criteria is an object, a choice is a map or a list" {
    const a = testing.allocator;
    const one = try json.parseRequestJson(a, "{\"u\":{\"type\":\"score\",\"instructions\":\"x\",\"criteria\":[\"one\"]}}");
    defer one.deinit();
    try testing.expectError(error.D1ScoreCriteria, Questions.init(a, one.value, 8));
    const noul = try json.parseRequestJson(a, "{\"u\":{\"type\":\"noul\",\"instructions\":\"x\",\"criteria\":[\"no\",\"yes\"]}}");
    defer noul.deinit();
    try testing.expectError(error.D1NoulCriteria, Questions.init(a, noul.value, 8));
    const choice = try json.parseRequestJson(a, "{\"u\":{\"type\":\"choice\",\"instructions\":\"x\",\"criteria\":\"a\"}}");
    defer choice.deinit();
    try testing.expectError(error.D1ChoiceCriteria, Questions.init(a, choice.value, 8));
}

test "d1 variant: D1-3B is the defaults; an LFM3 d1 reads set attention or is refused by name" {
    const a = testing.allocator;
    const three = try std.json.parseFromSlice(std.json.Value, a, "{\"auto_map\":{\"AutoModel\":\"modeling_d1.D1Model\"}}", .{});
    defer three.deinit();
    try testing.expectEqual(Variant{}, try variantOf(three.value.object));
    const two = try std.json.parseFromSlice(std.json.Value, a, "{\"auto_map\":{\"AutoModel\":\"modeling_d1_lfm3_vl.D1Model\"},\"d1_attention\":\"set\",\"d1_set_size\":16,\"d1_codes\":2,\"d1_numbers\":true}", .{});
    defer two.deinit();
    try testing.expectEqual(d1_2b, try variantOf(two.value.object));
    const causal = try std.json.parseFromSlice(std.json.Value, a, "{\"auto_map\":{\"AutoModel\":\"modeling_d1_lfm3_omni.D1Model\"},\"d1_attention\":\"causal\"}", .{});
    defer causal.deinit();
    try testing.expectError(error.D1UnsupportedAttention, variantOf(causal.value.object));
}

test {
    _ = set;
    _ = pictures;
}

/// A PNG up to its first, empty IDAT, `depth` bits of grey a pixel: what a size check may read.
fn pngHeader(w: u32, h: u32, depth: u8) [41]u8 {
    var out: [41]u8 = @splat(0);
    @memcpy(out[0..16], "\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR");
    std.mem.writeInt(u32, out[16..20], w, .big);
    std.mem.writeInt(u32, out[20..24], h, .big);
    out[24] = depth;
    @memcpy(out[37..41], "IDAT");
    return out;
}

// Bar: a header alone decides, so a refusal by size comes before any pixel is decoded; camera photos pass.
test "d1 images: a thin or oversized picture is refused from its header, one by one and in total" {
    const a = testing.allocator;
    const enc = std.base64.standard.Encoder;
    for ([_]struct { w: u32, h: u32, depth: u8, err: anyerror }{
        .{ .w = 1, .h = 1 << 24, .depth = 8, .err = error.D1ImageTooThin },
        .{ .w = 1 << 24, .h = 1, .depth = 8, .err = error.D1ImageTooThin },
        .{ .w = 16000, .h = 16000, .depth = 1, .err = error.D1ImageTooLarge },
        // Past the size check, these fail for having no pixels.
        .{ .w = 9248, .h = 6936, .depth = 8, .err = error.D1BadImages },
        .{ .w = 200, .h = 1, .depth = 8, .err = error.D1BadImages },
    }) |c| {
        const head = pngHeader(c.w, c.h, c.depth);
        var b64: [enc.calcSize(head.len)]u8 = undefined;
        var arr: std.json.Value = .{ .array = .init(a) };
        defer arr.array.deinit();
        try arr.array.append(.{ .string = enc.encode(&b64, &head) });
        try testing.expectError(c.err, decodeImages(a, arr, true));
    }
    var total: u64 = 0;
    const photo = pngHeader(8064, 6048, 8);
    try checkSize(&photo, &total);
    try checkSize(&photo, &total);
    try testing.expectError(error.D1ImagesTooLarge, checkSize(&photo, &total));
}

test "d1 images: a PNG data URI decodes to its RGB; a pack with no tower and junk are refused by name" {
    const a = testing.allocator;
    const rgb = [_]u8{ 255, 0, 0, 0, 128, 255 };
    const png = try @import("../../sdk/media/png.zig").encodeRgb(a, &rgb, 2, 1);
    defer a.free(png);
    const enc = std.base64.standard.Encoder;
    const uri = try a.alloc(u8, "data:image/png;base64,".len + enc.calcSize(png.len));
    defer a.free(uri);
    @memcpy(uri[0..22], "data:image/png;base64,");
    _ = enc.encode(uri[22..], png);
    var arr: std.json.Value = .{ .array = .init(a) };
    defer arr.array.deinit();
    try arr.array.append(.{ .string = uri });
    const ims = try decodeImages(a, arr, true);
    defer freeImages(a, ims);
    try testing.expectEqual(@as(usize, 1), ims.len);
    try testing.expectEqual(@as(u32, 2), ims[0].w);
    try testing.expectEqualSlices(u8, &rgb, ims[0].rgb);
    try testing.expectError(error.D1TextOnly, decodeImages(a, arr, false));
    var junk: std.json.Value = .{ .array = .init(a) };
    defer junk.array.deinit();
    try junk.array.append(.{ .string = "data:image/png;base64,AAAA" });
    try testing.expectError(error.D1BadImages, decodeImages(a, junk, true));
    const none = try decodeImages(a, null, false);
    defer a.free(none);
    try testing.expectEqual(@as(usize, 0), none.len);
}

test "d1 answers: an estimate's last value prints the request's own high, past i64 too" {
    const a = testing.allocator;
    const req = try json.parseRequestJson(a,
        \\{"big":{"type":"number","instructions":"How many?","range":[0,100000000000000000000],"step":50000000000000000000},
        \\ "f":{"type":"number","instructions":"How much?","range":[0,2.0],"step":1}}
    );
    defer req.deinit();
    var qs = try Questions.init(a, req.value, 4);
    defer qs.deinit(a);
    var p0 = [_]f64{ 0.0, 0.0, 1.0 };
    var p1 = [_]f64{ 0.0, 0.0, 1.0 };
    var probs = [_][]f64{ &p0, &p1 };
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    const none: set.Calibration = .{};
    try appendAnswers(a, &out, qs.qs, &probs, &none);
    try testing.expect(std.mem.indexOf(u8, out.items, "\"number\":100000000000000000000,") != null);
    try testing.expect(std.mem.indexOf(u8, out.items, "\"number\":2.0,") != null);
}
