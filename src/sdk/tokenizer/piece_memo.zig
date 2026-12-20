//! sdk/tokenizer/piece_memo.
//! Owns PieceMemo, PieceMemo.Slot, packWord8, memoIndex.
//!
//! Lock-free seqlock memo caching `1..8`-byte pre-tokens -> `1..4` token ids,
//! shared by every concurrent encode on a tokenizer (adapted from Sushi
//! v1.11.1's `PieceMemoSlot`, MIT). A word's ids depend on its bytes alone, so
//! a hit skips the byte-level expansion and merge loop entirely.

const std = @import("std");
const testing = std.testing;

pub const PieceMemo = struct {
    /// 32-byte aligned seqlock slot (two per cache line). `seq` odd means a
    /// writer holds the slot; readers miss. A writer CAS-claims the slot
    /// before touching the payload so racing writers never interleave a record.
    pub const Slot = struct {
        key: std.atomic.Value(u64) align(32) = .init(0),
        ids01: std.atomic.Value(u64) = .init(0),
        ids23: std.atomic.Value(u64) = .init(0),
        seq: std.atomic.Value(u32) = .init(0),
        meta: std.atomic.Value(u32) = .init(0),

        comptime {
            std.debug.assert(@sizeOf(@This()) == 32 and @alignOf(@This()) == 32);
        }
    };

    pub const max_word_len = 8;
    pub const max_ids = 4;

    slots: []Slot = &.{},

    /// `count` must be a power of two; an empty memo probes and stores nothing.
    pub fn init(allocator: std.mem.Allocator, count: usize) !PieceMemo {
        std.debug.assert(count == 0 or std.math.isPowerOfTwo(count));
        if (count == 0) return .{};
        const slots = try allocator.alloc(Slot, count);
        for (slots) |*s| s.* = .{};
        return .{ .slots = slots };
    }

    pub fn deinit(self: *PieceMemo, allocator: std.mem.Allocator) void {
        if (self.slots.len > 0) allocator.free(self.slots);
        self.slots = &.{};
    }

    /// Little-endian pack of a `1..8`-byte word into a u64 register key.
    inline fn packWord8(word: []const u8) u64 {
        return switch (word.len) {
            1 => word[0],
            2 => std.mem.readInt(u16, word[0..2], .little),
            3 => @as(u64, std.mem.readInt(u16, word[0..2], .little)) | (@as(u64, word[2]) << 16),
            4 => std.mem.readInt(u32, word[0..4], .little),
            5 => @as(u64, std.mem.readInt(u32, word[0..4], .little)) | (@as(u64, word[4]) << 32),
            6 => @as(u64, std.mem.readInt(u32, word[0..4], .little)) | (@as(u64, std.mem.readInt(u16, word[4..6], .little)) << 32),
            7 => @as(u64, std.mem.readInt(u32, word[0..4], .little)) | (@as(u64, std.mem.readInt(u16, word[4..6], .little)) << 32) | (@as(u64, word[6]) << 48),
            8 => std.mem.readInt(u64, word[0..8], .little),
            else => unreachable,
        };
    }

    inline fn memoIndex(key: u64, word_len: usize, mask: usize) usize {
        const h = (key ^ (@as(u64, word_len) *% 0x9E3779B97F4A7C15)) *% 0xBF58476D1CE4E5B9;
        return @as(usize, @intCast(h ^ (h >> 31))) & mask;
    }

    inline fn slotFor(self: *const PieceMemo, word: []const u8) *Slot {
        return &self.slots[memoIndex(packWord8(word), word.len, self.slots.len - 1)];
    }

    /// Reads `word`'s memoized ids into `out`, returning their count, or null on a
    /// miss. A writer mid-store is detected by an odd or changed `seq` and misses.
    pub fn probe(self: *const PieceMemo, word: []const u8, out: *[max_ids]u32) ?u8 {
        if (self.slots.len == 0 or word.len == 0 or word.len > max_word_len) return null;
        const st = slotFor(self, word);
        const s1 = st.seq.load(.acquire);
        if (s1 == 0 or (s1 & 1) != 0) return null;
        const key = packWord8(word);
        const k = st.key.load(.acquire);
        const m = st.meta.load(.acquire);
        if (k != key or (m & 0xFF) != word.len) return null;
        const p01 = st.ids01.load(.acquire);
        const p23 = st.ids23.load(.acquire);
        if (st.seq.load(.monotonic) != s1) return null;
        const cnt: usize = (m >> 8) & 0xFF;
        if (cnt < 1 or cnt > max_ids) return null;
        out[0] = @truncate(p01);
        if (cnt >= 2) out[1] = @truncate(p01 >> 32);
        if (cnt >= 3) out[2] = @truncate(p23);
        if (cnt == 4) out[3] = @truncate(p23 >> 32);
        return @intCast(cnt);
    }

    /// Memoizes `word` -> `ids` when `ids` fits a slot (`1..4`). Words producing
    /// more ids keep the slow path every time — they are rare enough that a
    /// memo slot buys nothing.
    pub fn store(self: *const PieceMemo, word: []const u8, ids: []const u32) void {
        if (self.slots.len == 0 or word.len == 0 or word.len > max_word_len) return;
        if (ids.len == 0 or ids.len > max_ids) return;
        const st = slotFor(self, word);
        const s0 = st.seq.load(.monotonic);
        if ((s0 & 1) != 0 or s0 > std.math.maxInt(u32) - 4) return;
        if (st.seq.cmpxchgWeak(s0, s0 + 1, .acq_rel, .monotonic) != null) return;
        const p01: u64 = @as(u64, ids[0]) | (if (ids.len >= 2) @as(u64, ids[1]) << 32 else 0);
        const p23: u64 = (if (ids.len >= 3) @as(u64, ids[2]) else 0) | (if (ids.len == 4) @as(u64, ids[3]) << 32 else 0);
        st.key.store(packWord8(word), .release);
        st.meta.store(@as(u32, @intCast(word.len)) | (@as(u32, @intCast(ids.len)) << 8), .release);
        st.ids01.store(p01, .release);
        st.ids23.store(p23, .release);
        st.seq.store(s0 + 2, .release);
    }
};

test "packWord8 round-trips 1..8 byte words" {
    try testing.expectEqual(@as(u64, 'a'), PieceMemo.packWord8("a"));
    try testing.expectEqual(@as(u64, 0x6261), PieceMemo.packWord8("ab"));
    try testing.expectEqual(std.mem.readInt(u64, "abcdefgh", .little), PieceMemo.packWord8("abcdefgh"));
    // A trailing zero byte packs identically; the slot's meta length disambiguates.
    try testing.expect(PieceMemo.packWord8("ab") == PieceMemo.packWord8("ab\x00"));
    try testing.expect(PieceMemo.packWord8("abc") != PieceMemo.packWord8("abd"));
}

test "probe misses on an empty memo" {
    var memo: PieceMemo = .{};
    var out: [4]u32 = undefined;
    try testing.expect(memo.probe("ab", &out) == null);
}

test "store then probe returns the same ids" {
    var memo = try PieceMemo.init(testing.allocator, 256);
    defer memo.deinit(testing.allocator);
    var out: [4]u32 = undefined;

    try testing.expect(memo.probe("the", &out) == null);
    memo.store("the", &[_]u32{ 7, 8 });
    const n = memo.probe("the", &out);
    try testing.expectEqual(@as(?u8, 2), n);
    try testing.expectEqualSlices(u32, &[_]u32{ 7, 8 }, out[0..n.?]);
}

test "every payload width 1..4 round-trips" {
    var memo = try PieceMemo.init(testing.allocator, 256);
    defer memo.deinit(testing.allocator);
    var out: [4]u32 = undefined;
    const cases = [_][]const u32{
        &[_]u32{42},
        &[_]u32{ 42, 43 },
        &[_]u32{ 42, 43, 44 },
        &[_]u32{ 42, 43, 44, 45 },
    };
    for (cases, 0..) |ids, i| {
        const word = [_]u8{ 'w', @intCast('0' + i) };
        memo.store(&word, ids);
        const n = memo.probe(&word, &out);
        try testing.expectEqual(@as(?u8, @intCast(ids.len)), n);
        try testing.expectEqualSlices(u32, ids, out[0..n.?]);
    }
}

test "a different word or length misses" {
    var memo = try PieceMemo.init(testing.allocator, 256);
    defer memo.deinit(testing.allocator);
    var out: [4]u32 = undefined;
    memo.store("the", &[_]u32{7});
    try testing.expect(memo.probe("and", &out) == null);
    try testing.expect(memo.probe("the\x00", &out) == null);
    // Same bytes never alias a different length: the meta length guards.
    memo.store("the\x00", &[_]u32{ 1, 2 });
    try testing.expectEqual(@as(?u8, 1), memo.probe("the", &out));
    try testing.expectEqual(@as(?u8, 2), memo.probe("the\x00", &out));
}

test "store ignores words or payloads outside the slot bounds" {
    var memo = try PieceMemo.init(testing.allocator, 256);
    defer memo.deinit(testing.allocator);
    var out: [4]u32 = undefined;
    memo.store("ninebytes", &[_]u32{1});
    memo.store("ok", &[_]u32{ 1, 2, 3, 4, 5 });
    memo.store("empty", &[_]u32{});
    try testing.expect(memo.probe("ninebytes", &out) == null);
    try testing.expect(memo.probe("ok", &out) == null);
    try testing.expect(memo.probe("empty", &out) == null);
}

test "a later store for the same word wins" {
    var memo = try PieceMemo.init(testing.allocator, 256);
    defer memo.deinit(testing.allocator);
    var out: [4]u32 = undefined;
    memo.store("the", &[_]u32{7});
    memo.store("the", &[_]u32{ 9, 10 });
    const n = memo.probe("the", &out);
    try testing.expectEqual(@as(?u8, 2), n);
    try testing.expectEqualSlices(u32, &[_]u32{ 9, 10 }, out[0..n.?]);
}

test "concurrent stores and probes stay coherent" {
    const workers = 4;
    const per_worker = 64;
    var memo = try PieceMemo.init(testing.allocator, 1024);
    defer memo.deinit(testing.allocator);

    const Runner = struct {
        fn run(m: *const PieceMemo, base: usize) void {
            var buf: [PieceMemo.max_word_len]u8 = undefined;
            var out: [PieceMemo.max_ids]u32 = undefined;
            var i: usize = 0;
            while (i < per_worker) : (i += 1) {
                const v = base + i;
                const word = std.fmt.bufPrint(&buf, "w{d}", .{v}) catch unreachable;
                const ids = [_]u32{ @intCast(v), @intCast(v + 1) };
                m.store(word, &ids);
                if (m.probe(word, &out)) |n| {
                    std.debug.assert(n == 2);
                    // A hit is always some complete record for this exact
                    // word; each word is stored once, so it must be ours.
                    std.debug.assert(out[0] == v and out[1] == v + 1);
                }
            }
        }
    };
    var threads: [workers]std.Thread = undefined;
    for (0..workers) |t| {
        threads[t] = try std.Thread.spawn(.{}, Runner.run, .{ &memo, t * per_worker });
    }
    for (threads) |t| t.join();

    var buf: [PieceMemo.max_word_len]u8 = undefined;
    var out: [PieceMemo.max_ids]u32 = undefined;
    var hits: usize = 0;
    for (0..workers * per_worker) |v| {
        const word = std.fmt.bufPrint(&buf, "w{d}", .{v}) catch unreachable;
        if (memo.probe(word, &out)) |n| {
            hits += 1;
            try testing.expectEqual(@as(u8, 2), n);
            try testing.expectEqual(@as(u32, @intCast(v)), out[0]);
            try testing.expectEqual(@as(u32, @intCast(v + 1)), out[1]);
        }
    }
    // All 256 distinct words fit the 1024-slot memo modulo hash collisions.
    try testing.expect(hits > 200);
}
