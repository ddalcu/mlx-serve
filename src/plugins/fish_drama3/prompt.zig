//! Drama 3 reference-bracket-v1 prompts and speaker-aware chunks, following mlx-audio's fish_drama3.
const std = @import("std");
const tokenizer = @import("../../sdk/tokenizer/tokenizer.zig");
const Tokenizer = tokenizer.Tokenizer;
const unicode = @import("../../sdk/tokenizer/pretokenize.zig");
const Allocator = std.mem.Allocator;
const Text = []const u8;
const List = std.ArrayList(Text);

pub const Turn = struct { text: Text, codes: []const [10]i32 };
pub const Prompt = struct { frames: [][11]i32, system_rows: usize };

pub fn checkTokenizer(tok: *const Tokenizer, begin: i32, end: i32, eos: i32) !void {
    for ([_]Text{ "<|semantic:0|>", "<|semantic:4095|>", "<|im_end|>" }, [_]i32{ begin, end, eos }) |name, id| {
        if ((tok.specialTokenId(name) orelse return error.TokenizerMismatch) != id) return error.TokenizerMismatch;
    }
}

const speaker_prefix = "<|speaker:";
const default_speaker = "<|speaker:0|>";

fn speakerTag(s: Text) ?Text {
    if (!std.mem.startsWith(u8, s, speaker_prefix)) return null;
    const body = s[speaker_prefix.len..];
    if (body.len < 3 or !std.ascii.isDigit(body[0])) return null;
    const digits: usize = if (body[0] == '1' and body[1] >= '0' and body[1] <= '5') 2 else 1;
    if (!std.mem.startsWith(u8, body[digits..], "|>")) return null;
    return s[0 .. speaker_prefix.len + digits + 2];
}

fn trimmed(s: Text) Text {
    var it = std.unicode.Utf8View.initUnchecked(s).iterator();
    var start: ?usize = null;
    var end: usize = 0;
    while (it.i < s.len) {
        const i = it.i;
        if (!tokenizer.isWhitespaceCp(it.nextCodepoint().?)) {
            if (start == null) start = i;
            end = it.i;
        }
    }
    return s[start orelse 0 .. end];
}

pub fn validate(s: Text) !void {
    if (!std.unicode.utf8ValidateSlice(s)) return error.InvalidUtf8;
    if (trimmed(s).len == 0) return error.EmptyText;
    for ([_]Text{ "<|im_start|>", "<|im_end|>", "<|voice|>", "<|text|>", "<|interleave|>", "<|semantic:" }) |token|
        if (std.mem.find(u8, s, token) != null) return error.StructuralToken;
    var pos: usize = 0;
    while (std.mem.findPos(u8, s, pos, "<|speaker")) |i| {
        const tag = speakerTag(s[i..]) orelse return error.InvalidSpeaker;
        pos = i + tag.len;
    }
}

// A clone with only punctuation can recite its reference. Cues such as [laughs] are valid.
pub fn requireContent(s: Text) !void {
    var it = (try std.unicode.Utf8View.init(s)).iterator();
    while (it.i < s.len) {
        if (speakerTag(s[it.i..])) |tag| {
            it.i += tag.len;
            continue;
        }
        const cp = it.nextCodepoint().?;
        if (unicode.isLetter(cp) or unicode.isDigit(cp)) return;
    }
    return error.EmptyText;
}

fn tagged(a: Allocator, s: Text, reference: bool) !Text {
    try validate(s);
    const body = trimmed(s);
    const tag = speakerTag(body) orelse return std.mem.concat(a, u8, &.{ default_speaker ++ " ", s });
    if (!reference) return s;
    const leading = std.mem.findScalar(u8, s, '<').?;
    return std.mem.concat(a, u8, &.{ tag, s[0..leading], s[leading + tag.len ..] });
}

const Builder = struct {
    a: Allocator,
    tok: *const Tokenizer,
    rows: std.ArrayList([11]i32) = .empty,

    // BPE must not merge the newline or space at the seam of two segments.
    fn text(b: *Builder, s: Text) !void {
        const ids = try b.tok.encode(b.a, s);
        defer b.a.free(ids);
        for (ids) |id| {
            const row = try b.rows.addOne(b.a);
            row.* = @splat(0);
            row[0] = std.math.cast(i32, id) orelse return error.TokenizerMismatch;
        }
    }

    fn audio(b: *Builder, codes: []const [10]i32) !void {
        if (codes.len == 0) return error.InvalidCodes;
        const base = b.tok.specialTokenId("<|semantic:0|>") orelse return error.TokenizerMismatch;
        for (codes) |frame| {
            for (frame) |code| if (code < 0 or code >= 4096) return error.InvalidCodes;
            const row = try b.rows.addOne(b.a);
            row[0] = @as(i32, @intCast(base)) + frame[0];
            row[1..].* = frame;
        }
    }

    fn turn(b: *Builder, s: Text) !void {
        try b.text("<|im_start|>user\n");
        try b.text(try tagged(b.a, s, false));
        try b.text("<|im_end|>\n");
        try b.text("<|im_start|>assistant\n<|voice|>");
    }
};

// A chunk may produce no codes. Any two earlier chunks can become the pinned and latest turns.
const Budget = struct {
    largest: usize = 0,
    second: usize = 0,

    fn include(b: *Budget, system: usize, target: usize, close: usize, max_frames: usize) !void {
        if (system + target + b.largest + b.second > 16384) return error.PromptTooLong;
        const turn = target + max_frames + close;
        b.second = @max(b.second, @min(turn, b.largest));
        b.largest = @max(b.largest, turn);
    }
};

const Rows = []const [11]i32;
pub const Completed = struct { index: usize, codes: []const [10]i32 };

pub const Plan = struct {
    tok: *const Tokenizer,
    system: Rows,
    turns: []Rows,
    close: Rows,

    pub fn assemble(plan: Plan, a: Allocator, history: []const Completed, index: usize) !Prompt {
        var b: Builder = .{ .a = a, .tok = plan.tok };
        try b.rows.appendSlice(a, plan.system);
        for (history) |turn| {
            try b.rows.appendSlice(a, plan.turns[turn.index]);
            try b.audio(turn.codes);
            try b.rows.appendSlice(a, plan.close);
        }
        try b.rows.appendSlice(a, plan.turns[index]);
        return .{ .frames = b.rows.items, .system_rows = plan.system.len };
    }
};

/// Tokenize every segment once before the first progress report commits stream headers.
pub fn prepare(a: Allocator, tok: *const Tokenizer, refs: []const Turn, chunks: []const Text, max_frames: usize, progress: ?*const @import("../../abi/media.zig").Progress) !Plan {
    var b: Builder = .{ .a = a, .tok = tok };
    try b.text("<|im_start|>system\n");
    try b.text(if (refs.len == 0) "convert the provided text to speech" else "convert the provided text to speech reference to the following:");
    for (refs, 1..) |ref, i| {
        try b.text(try std.fmt.allocPrint(a, "\n\n[Reference {d}]\nText: {s}\nSpeech: ", .{ i, try tagged(a, ref.text, true) }));
        try b.audio(ref.codes);
    }
    try b.text("<|im_end|>\n");
    const system = b.rows.items;
    b.rows = .empty;
    try b.text("<|im_end|>\n");
    const close = b.rows.items;
    const turns = try a.alloc(Rows, chunks.len);
    var budget: Budget = .{};
    for (chunks, turns) |text, *rows| {
        b.rows = .empty;
        try b.turn(text);
        rows.* = b.rows.items;
        try budget.include(system.len, rows.len, close.len, max_frames);
        if (progress) |p| if (p.boundary(p.ctx)) return error.Cancelled;
    }
    return .{ .tok = tok, .system = system, .turns = turns, .close = close };
}

/// Build a single teacher-forced prompt for the parity fixtures.
pub fn build(a: Allocator, tok: *const Tokenizer, refs: []const Turn, history: []const Turn, target: Text) !Prompt {
    const chunks = try a.alloc(Text, history.len + 1);
    const prior = try a.alloc(Completed, history.len);
    var max_frames: usize = 0;
    for (history, 0..) |turn, i| {
        chunks[i] = turn.text;
        prior[i] = .{ .index = i, .codes = turn.codes };
        max_frames = @max(max_frames, turn.codes.len);
    }
    chunks[history.len] = target;
    const plan = try prepare(a, tok, refs, chunks, max_frames, null);
    return plan.assemble(a, prior, history.len);
}

fn flatten(a: Allocator, s: Text) !Text {
    var it = std.unicode.Utf8View.initUnchecked(s).iterator();
    var out: std.ArrayList(u8) = .empty;
    var begin: usize = 0;
    var last: usize = 0;
    var newline = false;
    while (it.i < s.len) {
        const i = it.i;
        const cp = it.nextCodepoint().?;
        if (tokenizer.isWhitespaceCp(cp)) {
            newline = newline or switch (cp) {
                10...13, 0x85, 0x2028, 0x2029 => true,
                else => false,
            };
            continue;
        }
        if (newline) {
            try out.appendSlice(a, s[begin..last]);
            if (last > 0) try out.append(a, ' ');
            begin = i;
            newline = false;
        }
        last = it.i;
    }
    if (begin == 0) return s[0..if (newline) last else s.len];
    try out.appendSlice(a, s[begin..if (newline) last else s.len]);
    return out.items;
}

const limit = 300;

// The reference always cuts at sentences, then tries clauses and spaces only for oversized pieces.
const Pieces = struct {
    a: Allocator,
    out: *List,
    text: Text,
    budget: usize,
    start: usize = 0,
    end: usize = 0,

    fn flush(p: *Pieces) !void {
        const s = trimmed(p.text[p.start..p.end]);
        if (s.len > 0) try p.out.append(p.a, s);
        p.start = p.end;
    }

    fn append(p: *Pieces, n: usize) !void {
        if (p.end + n - p.start > p.budget) try p.flush();
        p.end += n;
    }

    fn freeText(p: *Pieces, s: Text, depth: u8) !void {
        if (s.len == 0) return;
        if (depth > 0 and s.len <= p.budget) return p.append(s.len);
        var it = std.unicode.Utf8View.initUnchecked(s).iterator();
        var cut: usize = 0;
        var prev: u21 = 0;
        while (it.i < s.len) {
            const i = it.i;
            const cp = it.nextCodepoint().?;
            if (depth == 3) {
                if (it.i - cut > p.budget) {
                    try p.append(i - cut);
                    cut = i;
                }
                continue;
            }
            const mark = switch (depth) {
                0 => switch (cp) {
                    '.' => !(unicode.isDigit(prev) and it.i < s.len and unicode.isDigit(std.unicode.utf8Decode(it.peek(1)) catch unreachable)),
                    '!', '?', ';', '。', '！', '？', '；', '…' => true,
                    else => false,
                },
                1 => switch (cp) {
                    ',', ':', '，', '：', '、' => true,
                    else => false,
                },
                else => cp == ' ',
            };
            prev = cp;
            if (mark) {
                try p.freeText(s[cut..it.i], depth + 1);
                cut = it.i;
            }
        }
        if (depth == 3) return p.append(s.len - cut);
        try p.freeText(s[cut..], depth + 1);
    }
};

const EndTags = std.StringHashMapUnmanaged(usize);

fn protected(s: Text, ends: *const EndTags) ?usize {
    if (s[0] == '[') {
        const end = std.mem.findAnyPos(u8, s, 1, "[]") orelse return null;
        return if (s[end] == ']') end + 1 else null;
    }
    if (s.len < 3) return null;
    if (s[1] == '|') {
        const end = std.mem.findAnyPos(u8, s, 2, "|>") orelse return null;
        return if (std.mem.startsWith(u8, s[end..], "|>")) end + 2 else null;
    }
    if (!std.ascii.isAlphabetic(s[1])) return null;
    var it = std.unicode.Utf8View.initUnchecked(s).iterator();
    it.i = 2;
    var n: usize = 2;
    while (it.nextCodepoint()) |cp| {
        if (cp != '-' and cp != '_' and !unicode.isLetter(cp) and !unicode.isDigit(cp)) break;
        if (cp != '-') n = it.i;
    }
    const name = s[1..n];
    const remaining = ends.get(name) orelse return null;
    if (remaining >= s.len) return null;
    var pos = (std.mem.findScalarPos(u8, s, n, '>') orelse return null) + 1;
    while (std.mem.findPos(u8, s, pos, "</")) |i| {
        pos = i + 2;
        if (std.mem.startsWith(u8, s[pos..], name) and pos + name.len < s.len and s[pos + name.len] == '>') return pos + name.len + 1;
    }
    return null;
}

fn byLength(a: Allocator, out: *List, s: Text, budget: usize) !void {
    if (trimmed(s).len == 0) return;
    if (s.len <= budget) return out.append(a, s);
    // An unmatched opening tag should not rescan the whole suffix for a close.
    var ends: EndTags = .empty;
    defer ends.deinit(a);
    var at: usize = 0;
    while (std.mem.findPos(u8, s, at, "</")) |i| {
        at = i + 2;
        const end = std.mem.findAnyPos(u8, s, at, "<>") orelse break;
        if (s[end] == '>') try ends.put(a, s[at..end], s.len - i);
    }
    var p: Pieces = .{ .a = a, .out = out, .text = s, .budget = budget };
    var pos: usize = 0;
    while (std.mem.findAnyPos(u8, s, pos, "[<")) |i| {
        const n = protected(s[i..], &ends) orelse {
            pos = i + 1;
            continue;
        };
        try p.freeText(s[p.end..i], 0);
        try p.append(n);
        pos = i + n;
    }
    try p.freeText(s[p.end..], 0);
    try p.flush();
}

/// Speak at most three distinct characters per chunk. Newlines here come only from joining turns.
pub fn split(a: Allocator, text: Text) ![]const Text {
    try validate(text);
    const s = try flatten(a, text);
    var chunks: List = .empty;
    if (std.mem.find(u8, s, speaker_prefix) == null) {
        try byLength(a, &chunks, s, limit);
        return chunks.items;
    }
    var speakers: u16 = 0;
    var chunk: std.ArrayList(u8) = .empty;
    var parts: List = .empty;
    var tag: Text = default_speaker;
    var pos: usize = 0;
    while (true) {
        const end = std.mem.findPos(u8, s, pos, speaker_prefix) orelse s.len;
        parts.clearRetainingCapacity();
        try byLength(a, &parts, s[pos..end], limit - tag.len - 1);
        const id = try std.fmt.parseInt(u4, tag[speaker_prefix.len .. tag.len - 2], 10);
        const mask = @as(u16, 1) << id;
        for (parts.items) |piece| {
            const n = tag.len + 1 + piece.len;
            if (chunk.items.len != 0 and (chunk.items.len + 1 + n > limit or @popCount(speakers | mask) > 3)) {
                try chunks.append(a, try chunk.toOwnedSlice(a));
                speakers = 0;
            }
            if (chunk.items.len != 0) try chunk.append(a, '\n');
            try chunk.print(a, "{s} {s}", .{ tag, piece });
            speakers |= mask;
        }
        if (end == s.len) break;
        tag = speakerTag(s[end..]) orelse return error.InvalidSpeaker;
        pos = end + tag.len;
    }
    if (chunk.items.len != 0) try chunks.append(a, chunk.items);
    if (chunks.items.len == 0) return error.EmptyText;
    return chunks.items;
}

pub fn tinyTokenizer(a: Allocator) !Text {
    const byte = @import("../../sdk/testing/byte_tokenizer.zig");
    var specials: std.ArrayList(byte.Special) = .empty;
    for ([_]Text{ "<|im_start|>", "<|im_end|>", "<|voice|>" }, 256..) |name, id| try specials.append(a, .{ .id = @intCast(id), .content = name });
    for (0..16) |i| try specials.append(a, .{ .id = @intCast(259 + i), .content = try std.fmt.allocPrint(a, "<|speaker:{d}|>", .{i}) });
    for ([_]u32{ 0, 4095 }) |i| try specials.append(a, .{ .id = 288 + i, .content = try std.fmt.allocPrint(a, "<|semantic:{d}|>", .{i}) });
    return byte.json(a, specials.items);
}

const testing = std.testing;

test "fish_drama3 preflight reserves both nonempty turns even across skipped chunks" {
    var budget = Budget{};
    try budget.include(100, 400, 2, 1024);
    try budget.include(100, 5000, 2, 1024);
    try budget.include(100, 1, 2, 1024);
    // A silent middle chunk leaves the two larger turns in history.
    const room = 16384 - 100 - (400 + 5000 + 2 * (2 + 1024));
    var exact = budget;
    try exact.include(100, room, 2, 1024);
    try testing.expectError(error.PromptTooLong, budget.include(100, room + 1, 2, 1024));
}

test "fish_drama3 prompt rejects role injection and noncanonical speaker numbers" {
    try validate("<|speaker:15|>[laughs] Hey!");
    try testing.expectError(error.InvalidUtf8, validate("\xff"));
    try testing.expectError(error.EmptyText, validate("\u{3000}\n"));
    for ([_]Text{ "<|im_start|>", "<|im_end|>", "<|voice|>", "<|text|>", "<|interleave|>", "a <|semantic:42|>" }) |s|
        try testing.expectError(error.StructuralToken, validate(s));
    for ([_]Text{ "<|speaker:16|>", "ab<|speaker:01|>", "<|speaker:1", "<|speaker:|>", "<|speaker:-1|>" }) |s|
        try testing.expectError(error.InvalidSpeaker, validate(s));
}

test "fish_drama3 prompt preserves cue boundaries, decimals, UTF-8, and speaker identity" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const chunks = try split(a, "\n A   B\r\n C<|speaker:1|>D<|speaker:2|>E<|speaker:3|>F");
    try testing.expectEqual(@as(usize, 2), chunks.len);
    try testing.expectEqualStrings("<|speaker:0|> A   B C\n<|speaker:1|> D\n<|speaker:2|> E", chunks[0]);
    try testing.expectEqualStrings("<|speaker:3|> F", chunks[1]);
    const chars: [105][3]u8 = @splat("語".*);
    const word = std.mem.asBytes(&chars);
    const prefix: [295]u8 = @splat('a');
    const long = try split(a, try std.mem.concat(a, u8, &.{ "<|speaker:15|>", word }));
    try testing.expectEqualStrings(try std.mem.concat(a, u8, &.{ "<|speaker:15|> ", word[0..285] }), long[0]);
    try testing.expectEqualStrings(try std.mem.concat(a, u8, &.{ "<|speaker:15|> ", word[285..] }), long[1]);
    for ([_]Text{ "[please. whisper]", "<style>say. this</style>", "<|a.b|>", "3.14159" }) |cue| {
        const parts = try split(a, try std.mem.concat(a, u8, &.{ &prefix, ". ", cue }));
        try testing.expectEqualStrings(try std.mem.concat(a, u8, &.{ &prefix, "." }), parts[0]);
        try testing.expectEqualStrings(cue, parts[1]);
    }
}

test "fish_drama3 prompt bracket layout and history place ten-code rows after speech prefixes" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = Tokenizer.initEmptyForTests(a, .byte_level_bpe);
    const segments = [_]Text{
        "<|im_start|>system\n",                                 "convert the provided text to speech reference to the following:",
        "\n\n[Reference 1]\nText: <|speaker:1|>  Hi\nSpeech: ", "<|im_end|>\n",
        "<|im_start|>user\n",                                   "<|speaker:0|> Hello",
        "<|im_start|>assistant\n<|voice|>",                     "<|speaker:2|>Bye",
    };
    for (segments, 0..) |s, i| try tok.special_tokens.put(s, @intCast(i));
    try tok.special_tokens.put("<|semantic:0|>", 248099);
    try tok.special_tokens.put("<|semantic:4095|>", 252194);
    try tok.special_tokens.put("<|im_end|>", 248046);
    try checkTokenizer(&tok, 248099, 252194, 248046);
    try testing.expectError(error.TokenizerMismatch, checkTokenizer(&tok, 248099, 252194, 1));
    const refs = [_]Turn{.{ .text = "  <|speaker:1|>Hi", .codes = &.{.{ 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 }} }};
    const history = [_]Turn{.{ .text = "Hello", .codes = &.{.{ 4, 3, 2, 1, 0, 0, 0, 0, 0, 0 }} }};
    const p = try build(a, &tok, &refs, &history, "<|speaker:2|>Bye");
    try testing.expectEqual(@as(usize, 5), p.system_rows);
    const ids = [_]i32{ 0, 1, 2, 248102, 3, 4, 5, 3, 6, 248103, 3, 4, 7, 3, 6 };
    try testing.expectEqual(ids.len, p.frames.len);
    for (p.frames, ids, 0..) |frame, id, i| {
        try testing.expectEqual(id, frame[0]);
        const want = switch (i) {
            3 => refs[0].codes[0],
            9 => history[0].codes[0],
            else => @as([10]i32, @splat(0)),
        };
        try testing.expectEqualSlices(i32, &want, frame[1..]);
    }
}

test "fish_drama3 prompt keeps long speaker directions and unicode named spans intact" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const long: [300]u8 = @splat('!');
    const cue = try std.mem.concat(a, u8, &.{ "<whísper>", &long, "</whísper>" });
    const chunks = try split(a, try std.mem.concat(a, u8, &.{ "Hello. ", cue, " Good night." }));
    try testing.expectEqual(@as(usize, 3), chunks.len);
    try testing.expectEqualStrings("Hello.", chunks[0]);
    try testing.expectEqualStrings(cue, chunks[1]);
    try testing.expectEqualStrings("Good night.", chunks[2]);
    try testing.expectError(error.EmptyText, split(a, "<|speaker:4|> \u{3000}"));
}

test "fish_drama3 tagged chunks charge the separator and keep protected spans intact" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const word: [136]u8 = @splat('x');
    const first = try std.mem.concat(a, u8, &.{ "<|speaker:0|>", &word });
    const second = try std.mem.concat(a, u8, &.{ "<|speaker:1|>", &word });
    const both = try std.mem.concat(a, u8, &.{ first, second });
    const exact = try split(a, both[0 .. both.len - 1]);
    try testing.expectEqual(@as(usize, 1), exact.len);
    try testing.expectEqual(@as(usize, 300), exact[0].len);
    const over = try split(a, both);
    try testing.expectEqual(@as(usize, 2), over.len);
    const direction: [300]u8 = @splat('x');
    const cue = try std.mem.concat(a, u8, &.{ "[", &direction, "]" });
    const kept = try split(a, try std.mem.concat(a, u8, &.{ "<|speaker:15|>", cue }));
    try testing.expectEqualStrings(try std.mem.concat(a, u8, &.{ "<|speaker:15|> ", cue }), kept[0]);
}

test "fish_drama3 cloned turns require spoken content or a cue beyond the speaker tag" {
    for ([_]Text{ "...", " …！？", "<|speaker:10|> ...", "<|speaker:0|>\n<|speaker:1|>!" }) |s|
        try testing.expectError(error.EmptyText, requireContent(s));
    for ([_]Text{ "[laughs]", "<|speaker:15|> [叹气]", "你好。", "…déjà", "٥" }) |s|
        try requireContent(s);
}
