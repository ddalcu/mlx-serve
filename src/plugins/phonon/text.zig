//! Phonon uses a SentencePiece unigram vocabulary. Score the most likely segmentation
//! of each metaspace-prefixed word, falling back to the tokenizer's byte ids.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Tokenizer = struct {
    const Flag = struct { word: bool, stop: bool };
    const Piece = struct { id: i32, score: f64 };
    pieces: std.StringHashMapUnmanaged(Piece) = .empty,
    flags: []Flag,
    max_len: usize = 0,
    floor: f64 = 0,
    byte0: ?i32 = null,

    pub fn parse(a: Allocator, json: []const u8, bins: usize) !Tokenizer {
        const Spec = struct { model: struct { type: []const u8, vocab: []const struct { []const u8, f64 } } };
        const spec = try std.json.parseFromSliceLeaky(Spec, a, json, .{ .ignore_unknown_fields = true });
        if (!std.mem.eql(u8, spec.model.type, "Unigram") or spec.model.vocab.len != bins) return error.UnsupportedTokenizer;
        var self = Tokenizer{ .flags = try a.alloc(Flag, bins) };
        try self.pieces.ensureTotalCapacity(a, @intCast(bins));
        for (spec.model.vocab, 0..) |p, i| {
            const word = p[0];
            self.flags[i] = .{ .word = std.mem.startsWith(u8, word, "▁"), .stop = false };
            for ([_][]const u8{ ".", "!", "...", "?", "。", "！", "？", "।", "؟" }) |mark| {
                if (std.mem.eql(u8, word, mark)) self.flags[i].stop = true;
            }
            if (word.len == 0 or word[0] == 0) continue;
            if (word.len > 1024 or !std.math.isFinite(p[1])) return error.UnsupportedTokenizer;
            if (std.mem.eql(u8, word, "<0x00>") and i + 256 <= bins) self.byte0 = @intCast(i);
            self.pieces.putAssumeCapacity(word, .{ .id = @intCast(i), .score = p[1] });
            self.max_len = @max(self.max_len, word.len);
            self.floor = @min(self.floor, p[1]);
        }
        return self;
    }

    /// Keep sentences together up to 50 tokens. Only break an oversized
    /// sentence at a word boundary when it would exceed 200 tokens.
    pub fn chunk(self: *const Tokenizer, ids: []const i32) struct { len: usize, tail: usize } {
        var last_word: usize = 0;
        var last_stop: usize = 0;
        var n: usize = 0;
        for (ids[0..@min(200, ids.len)], 0..) |id, i| {
            const flag = self.flags[@intCast(id)];
            if (flag.word) last_word = i;
            if (i > 0 and self.flags[@intCast(ids[i - 1])].stop and !flag.stop) {
                if (i > 50) {
                    n = if (last_stop == 0) i else last_stop;
                    break;
                }
                last_stop = i;
            }
        } else {
            n = if (ids.len > 50 and last_stop > 0) last_stop else if (ids.len <= 200) ids.len else if (last_word > 0) last_word else 200;
        }
        var words: usize = 0;
        for (ids[0..n]) |id| words += @intFromBool(self.flags[@intCast(id)].word);
        return .{ .len = n, .tail = if (words <= 4) 3 else 1 };
    }
    const Path = struct { start: usize = 0, score: f64 = -std.math.inf(f64), id: i32 = -1 };
    pub fn encode(self: *const Tokenizer, a: Allocator, raw: []const u8) ![]const i32 {
        var text: std.ArrayList(u8) = .empty;
        var words = std.mem.tokenizeAny(u8, raw, " \t\r\n");
        var count: usize = 0;
        var last: u21 = 0;
        while (words.next()) |word| {
            try text.appendSlice(a, "▁");
            const at = text.items.len;
            var it = (try std.unicode.Utf8View.init(word)).iterator();
            while (it.nextCodepointSlice()) |s| {
                const cp = try std.unicode.utf8Decode(s);
                last = cp;
                switch (cp) {
                    0x2018, 0x2019, 0x02bc => try text.append(a, 39),
                    0x201c, 0x201d, 0xab, 0xbb => try text.append(a, '"'),
                    0x2010, 0x2011, 0x2012, 0x2015 => try text.append(a, '-'),
                    else => try text.appendSlice(a, s),
                }
            }
            if (count == 0) text.items[at] = std.ascii.toUpper(text.items[at]);
            count += 1;
        }
        if (count == 0) return error.EmptyText;
        switch (last) {
            0x3040...0x30ff, 0x3400...0x9fff, 0xf900...0xfaff, 0xff66...0xff9f, 0x20000...0x2fa1f => try text.appendSlice(a, "。"),
            0x900...0x97f => try text.appendSlice(a, "।"),
            '0'...'9', 'a'...'z', 'A'...'Z', 0xc0...0x2af, 0x370...0x52f, 0x621...0x64a, 0xac00...0xd7a3 => try text.append(a, '.'),
            else => {},
        }
        const path = try a.alloc(Path, text.items.len + 1);
        @memset(path, .{});
        path[0].score = 0;
        var start: usize = 0;
        while (start < text.items.len) {
            const width = try std.unicode.utf8ByteSequenceLength(text.items[start]);
            var single = false;
            var end = start + width;
            while (end <= @min(start + self.max_len, text.items.len)) : (end += 1) {
                if (end >= start + width + 3 and std.mem.eql(u8, text.items[end - 3 .. end], "▁")) break;
                const piece = self.pieces.get(text.items[start..end]) orelse continue;
                single = single or end == start + width;
                const score = path[start].score + piece.score;
                if (score > path[end].score) path[end] = .{ .start = start, .score = score, .id = piece.id };
            }
            const fallback = path[start].score + self.floor - 10;
            if (!single and fallback > path[start + width].score) path[start + width] = .{ .start = start, .score = fallback };
            start += width;
        }
        var tokens: std.ArrayList(i32) = .empty;
        var i = text.items.len;
        while (i > 0) {
            const node = path[i];
            if (node.id >= 0) try tokens.append(a, node.id) else if (self.byte0) |base| {
                var j = i;
                while (j > node.start) {
                    j -= 1;
                    try tokens.append(a, base + text.items[j]);
                }
            } else try tokens.append(a, 0);
            i = node.start;
        }
        std.mem.reverse(i32, tokens.items);
        return tokens.items;
    }
};

test "phonon: unigram path maximizes total score and adds a full stop" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const t = try Tokenizer.parse(a,
        \\{"model":{"type":"Unigram","vocab":[["▁A",-1],["▁Ab",-4],["b",-1],[".",-1]]}}
    , 4);
    const p = try t.encode(a, " ab ");
    try std.testing.expectEqualSlices(i32, &.{ 0, 2, 3 }, p);
    try std.testing.expectEqual(@as(usize, 3), t.chunk(p).tail);
}
