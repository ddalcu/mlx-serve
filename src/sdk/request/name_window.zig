//! The tool-call name window: after the atomic call opener, the next bytes are held to a byte trie over the
//! declared names (`\n<function=NAME>`), released at the name's `>`.
const std = @import("std");
const TokenBytes = @import("../grammar/token_mask.zig").TokenBytes;

/// One byte edge of the trie; a node's edges are siblings in one list.
const Node = struct { first: u32 = NONE, next: u32 = NONE, byte: u8 = 0, terminal: bool = false };
const NONE = std.math.maxInt(u32);

pub const NameWindow = struct {
    opener_id: u32,
    nodes: []const Node,
    token_bytes: *const TokenBytes,
    /// `[vocab]` scratch the mask is built into.
    mask: []bool,
    /// The trie node the published tokens stand at; null = outside a call's name.
    at: ?u32 = null,
    /// How far into the published ids the window has looked.
    cursor: usize = 0,
    /// The window forwarded tokens: its release is owed.
    owed: bool = false,
    /// One of those forwards no drafter saw: spec decode re-syncs at the release.
    unseen: bool = false,

    /// `spellings` are the bytes after the opener up to and including each name's terminator.
    pub fn init(arena: std.mem.Allocator, opener_id: u32, spellings: []const []const u8, token_bytes: *const TokenBytes) !NameWindow {
        var nodes: std.ArrayList(Node) = .empty;
        try nodes.append(arena, .{});
        for (spellings) |s| {
            var n: u32 = 0;
            for (s) |b| n = child(nodes.items, n, b) orelse blk: {
                const id: u32 = @intCast(nodes.items.len);
                try nodes.append(arena, .{ .byte = b, .next = nodes.items[n].first });
                nodes.items[n].first = id;
                break :blk id;
            };
            nodes.items[n].terminal = true;
        }
        return .{ .opener_id = opener_id, .nodes = nodes.items, .token_bytes = token_bytes, .mask = try arena.alloc(bool, token_bytes.bytes.len) };
    }

    fn child(nodes: []const Node, n: u32, b: u8) ?u32 {
        var c = nodes[n].first;
        while (c != NONE) : (c = nodes[c].next) if (nodes[c].byte == b) return c;
        return null;
    }

    /// The node `bytes` lead to from `n`: null off the trie, `NONE` past a terminator (the rest is free).
    fn walk(self: *const NameWindow, n: u32, bytes: []const u8) ?u32 {
        var at = n;
        for (bytes) |b| {
            at = child(self.nodes, at, b) orelse return null;
            if (self.nodes[at].terminal) return NONE;
        }
        return at;
    }

    /// The window state after `id`: opened by the opener, closed by a name's terminator or a step off the trie.
    pub fn after(self: *const NameWindow, at: ?u32, id: u32) ?u32 {
        const n = at orelse return if (id == self.opener_id) 0 else null;
        const bytes = (if (id < self.token_bytes.bytes.len) self.token_bytes.bytes[id] else null) orelse return null;
        const next = self.walk(n, bytes) orelse return null;
        return if (next == NONE) null else next;
    }

    pub fn observe(self: *NameWindow, ids: []const u32) void {
        while (self.cursor < ids.len) : (self.cursor += 1) self.at = self.after(self.at, ids[self.cursor]);
    }

    /// Inside a name, or owed its release: each tick must run `toolNameTick`, so a decode path that samples
    /// without the per-row guards (the MTP planner's drain) yields to the guarded one.
    pub fn holds(self: *NameWindow, ids: []const u32) bool {
        self.observe(ids);
        return self.at != null or self.owed;
    }

    /// Mark in `mask` the tokens that keep to the trie from `n`; returns how many. Only the buckets of the
    /// node's own first and second bytes are walked, never the vocabulary.
    pub fn buildMask(self: *NameWindow, n: u32) u32 {
        const tb = self.token_bytes;
        @memset(self.mask, false);
        var count: u32 = 0;
        var c = self.nodes[n].first;
        while (c != NONE) : (c = self.nodes[c].next) {
            const b = self.nodes[c].byte;
            for (tb.by_first_single[b]) |id| self.mask[id] = true;
            count += @intCast(tb.by_first_single[b].len);
            const multi = tb.by_first_multi[b];
            const ids = multi.items(.id);
            const offs = multi.items(.off);
            const lens = multi.items(.len);
            const free_tail = self.nodes[c].terminal;
            for (0..256) |second| {
                if (!free_tail and child(self.nodes, c, @intCast(second)) == null) continue;
                const lo = tb.second_off[b][second];
                const hi = tb.second_off[b][second + 1];
                for (ids[lo..hi], offs[lo..hi], lens[lo..hi]) |id, off, len| {
                    if (self.walk(n, tb.probe_bytes[off..][0..len]) == null) continue;
                    self.mask[id] = true;
                    count += 1;
                }
            }
        }
        return count;
    }
};

// ── tests ──

const testing = std.testing;
const OPEN: u32 = 1;

/// A toy vocabulary: 0 = EOS, 1 = the atomic opener, then the byte strings listed.
fn toyVocab(arena: *std.heap.ArenaAllocator, words: []const []const u8) !TokenBytes {
    const a = arena.allocator();
    const bytes = try a.alloc(?[]const u8, words.len + 2);
    bytes[0] = null;
    bytes[1] = null;
    for (words, 2..) |w, i| bytes[i] = try a.dupe(u8, w);
    return TokenBytes.init(arena.*, bytes, 0);
}

fn idOf(words: []const []const u8, w: []const u8) u32 {
    for (words, 2..) |x, i| if (std.mem.eql(u8, x, w)) return @intCast(i);
    unreachable;
}

const WORDS = [_][]const u8{ "\n", "<", "function", "=", "=read", "=read_file", "=app", ".service", "_file", ">", ">\n", "\n<", "hello", "=re", "ad", "x" };

test "NameWindow: the trie admits only declared names, a prefix pair included, and releases at the terminator" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    var tb = try toyVocab(&arena, &WORDS);
    defer tb.deinit();
    var w = try NameWindow.init(tb.arena.allocator(), OPEN, &.{ "\n<function=read>", "\n<function=read_file>" }, &tb);

    try testing.expectEqual(@as(?u32, null), w.after(null, idOf(&WORDS, "hello")));
    const opened = w.after(null, OPEN).?;
    var at: ?u32 = opened;
    for ([_][]const u8{ "\n", "<", "function", "=read" }) |t| at = w.after(at, idOf(&WORDS, t));
    try testing.expect(at != null);
    // `read` is whole: its terminator releases; `_file` continues to the longer name.
    try testing.expectEqual(@as(?u32, null), w.after(at, idOf(&WORDS, ">\n")));
    const longer = w.after(at, idOf(&WORDS, "_file")).?;
    try testing.expectEqual(@as(?u32, null), w.after(longer, idOf(&WORDS, ">")));
    // An undeclared continuation and a special token step off the trie.
    try testing.expectEqual(@as(?u32, null), w.after(at, idOf(&WORDS, ".service")));
    try testing.expectEqual(@as(?u32, null), w.after(at, 0));

    // observe walks the published ids once each.
    w.observe(&.{ idOf(&WORDS, "hello"), OPEN, idOf(&WORDS, "\n<"), idOf(&WORDS, "function") });
    try testing.expect(w.at != null);
    w.observe(&.{ idOf(&WORDS, "hello"), OPEN, idOf(&WORDS, "\n<"), idOf(&WORDS, "function"), idOf(&WORDS, "=read"), idOf(&WORDS, ">") });
    try testing.expectEqual(@as(?u32, null), w.at);
}

test "NameWindow.holds: every tick from the opener to the release, and none outside a call" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    var tb = try toyVocab(&arena, &WORDS);
    defer tb.deinit();
    var w = try NameWindow.init(tb.arena.allocator(), OPEN, &.{"\n<function=read>"}, &tb);
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(testing.allocator);

    try ids.append(testing.allocator, idOf(&WORDS, "hello"));
    try testing.expect(!w.holds(ids.items));
    try ids.append(testing.allocator, OPEN);
    // One window token per tick, as `toolNameTick` commits them; each owes the release.
    for ([_][]const u8{ "\n<", "function", "=read" }) |t| {
        try testing.expect(w.holds(ids.items));
        try ids.append(testing.allocator, idOf(&WORDS, t));
        w.owed = true;
    }
    try ids.append(testing.allocator, idOf(&WORDS, ">"));
    // The name is closed but its release is still owed: the next tick stays guarded.
    try testing.expect(w.holds(ids.items));
    try testing.expectEqual(@as(?u32, null), w.at);
    w.owed = false;
    try ids.append(testing.allocator, idOf(&WORDS, "hello"));
    try testing.expect(!w.holds(ids.items));
}

test "NameWindow.buildMask: at the name, declared spellings and their split pieces only" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    var tb = try toyVocab(&arena, &WORDS);
    defer tb.deinit();
    var w = try NameWindow.init(tb.arena.allocator(), OPEN, &.{ "\n<function=read>", "\n<function=read_file>" }, &tb);

    var at: ?u32 = w.after(null, OPEN);
    for ([_][]const u8{ "\n<", "function" }) |t| at = w.after(at, idOf(&WORDS, t));
    try testing.expectEqual(@as(u32, 4), w.buildMask(at.?));
    for ([_][]const u8{ "=", "=read", "=read_file", "=re" }) |t| try testing.expect(w.mask[idOf(&WORDS, t)]);
    try testing.expect(!w.mask[idOf(&WORDS, "=app")]);
    try testing.expect(!w.mask[0]);

    // After a whole name, the terminator and a token that runs past it are both legal; another name's piece too.
    at = w.after(at, idOf(&WORDS, "=read"));
    try testing.expectEqual(@as(u32, 3), w.buildMask(at.?));
    for ([_][]const u8{ ">", ">\n", "_file" }) |t| try testing.expect(w.mask[idOf(&WORDS, t)]);

    // Right after the opener: the newline, alone or joined to the `<`.
    try testing.expectEqual(@as(u32, 2), w.buildMask(w.after(null, OPEN).?));
    try testing.expect(w.mask[idOf(&WORDS, "\n")] and w.mask[idOf(&WORDS, "\n<")]);
}
