//! Online suffix automaton over a request's committed token stream.
//!
//! Pure-data drafting helper, sibling to `pld_index.zig`: prompt-lookup's
//! `PldLookup.findMatch` answers "what followed the last `key_len`-gram" with a
//! linear scan per query. A suffix automaton answers the wider question — "what
//! is the longest suffix of this context that occurred before, and where" — in
//! O(match) after an O(tokens) online build, and reports the first, last and
//! previous end positions of the match for free.
//!
//! Positions are 1-based end positions into the committed stream: a match of
//! `len` tokens ending at `pos` is `committed[pos - len .. pos]`. The draft it
//! suggests is `committed[pos .. pos + max_draft]`.
//!
//! Edit-reuse drafting: a request-local instance is extended as tokens commit;
//! when a user edit rewrites earlier context, `reset()` + `extendAll` rebuilds
//! in O(tokens) — still cheaper than the per-round scans it replaces when a
//! request issues more than one lookup. Zero VRAM: states live in CPU memory
//! owned by the request (≤ 2n states for n committed tokens, transitions in
//! per-state hash maps for the sparse token alphabet).

const std = @import("std");

pub const NONE = std.math.maxInt(u32);

/// A match's identity: how long it is and where it ends — first, last and the
/// previous site before that. `prev` is NONE when the match occurred once.
pub const Occurrence = struct {
    len: u32, // matched tokens
    first_pos: u32, // earliest end position
    last_pos: u32, // latest end position
    prev_pos: u32, // second-latest end position, or NONE

    /// End position of the latest occurrence strictly before `bound`, or NONE.
    /// The tail's own site is skipped the way `findMatch`'s `last_start` skip is.
    /// Top-2 tracking can hide a site older than `prev_pos`; `first_pos` is the
    /// fallback — an older site beats no draft, at the cost of KV locality.
    pub fn before(self: Occurrence, bound: u32) u32 {
        if (self.last_pos < bound) return self.last_pos;
        if (self.prev_pos != NONE and self.prev_pos < bound) return self.prev_pos;
        if (self.first_pos < bound) return self.first_pos;
        return NONE;
    }
};

const State = struct {
    link: u32, // suffix link; NONE only on the root
    len: u32, // longest member length of this equivalence class
    first_pos: u32, // min endpos: every class member occurs ending here
    occ1: u32, // largest endpos after propagate(); NONE until then
    occ2: u32, // second-largest endpos, or NONE
    next: std.AutoHashMap(u32, u32), // token -> state

    fn deinit(self: *State) void {
        self.next.deinit();
    }
};

pub const SuffixAutomaton = struct {
    alloc: std.mem.Allocator,
    states: std.ArrayList(State),
    order: std.ArrayList(u32), // propagate() scratch: state ids sorted by len desc
    last: u32, // state of the whole committed stream
    total: u32, // tokens fed so far (also the stream's end position)
    dirty: bool, // extends since the last propagate()

    pub fn init(alloc: std.mem.Allocator) !SuffixAutomaton {
        var sam = SuffixAutomaton{
            .alloc = alloc,
            .states = .empty,
            .order = .empty,
            .last = 0,
            .total = 0,
            .dirty = false,
        };
        try sam.states.append(alloc, .{
            .link = NONE,
            .len = 0,
            .first_pos = 0,
            .occ1 = NONE,
            .occ2 = NONE,
            .next = std.AutoHashMap(u32, u32).init(alloc),
        });
        return sam;
    }

    pub fn deinit(self: *SuffixAutomaton) void {
        for (self.states.items) |*s| s.deinit();
        self.states.deinit(self.alloc);
        self.order.deinit(self.alloc);
    }

    /// Drop all states; the next `extend` starts a fresh stream. The root's edge
    /// map must clear too — its entries would still name the dropped states.
    pub fn reset(self: *SuffixAutomaton) void {
        for (self.states.items[1..]) |*s| s.deinit();
        self.states.shrinkRetainingCapacity(1);
        self.order.shrinkRetainingCapacity(0);
        self.states.items[0].next.clearRetainingCapacity();
        self.states.items[0].occ1 = NONE;
        self.states.items[0].occ2 = NONE;
        self.last = 0;
        self.total = 0;
        self.dirty = false;
    }

    /// `src` names a state whose edges the new state copies; the copy runs
    /// before `states` grows, so no map pointer survives the append.
    fn addState(self: *SuffixAutomaton, len: u32, link: u32, first_pos: u32,
        src: ?u32) !u32 {
        var edges = std.AutoHashMap(u32, u32).init(self.alloc);
        errdefer edges.deinit();
        if (src) |s| {
            var it = self.states.items[s].next.iterator();
            while (it.next()) |e| try edges.put(e.key_ptr.*, e.value_ptr.*);
        }
        const id: u32 = @intCast(self.states.items.len);
        try self.states.append(self.alloc, .{
            .link = link,
            .len = len,
            .first_pos = first_pos,
            .occ1 = first_pos, // the creation position is always in this class's endpos
            .occ2 = NONE,
            .next = edges,
        });
        return id;
    }

    /// Feed one committed token. Amortized O(1): each call adds at most two
    /// states and walks the suffix-link chain only where edges are missing.
    pub fn extend(self: *SuffixAutomaton, token: u32) !void {
        self.total += 1;
        errdefer self.total -= 1;
        const cur = try self.addState(self.states.items[self.last].len + 1, 0, self.total, null);
        var p = self.last;
        while (p != NONE and !self.states.items[p].next.contains(token)) {
            try self.states.items[p].next.put(token, cur);
            p = self.states.items[p].link;
        }
        if (p == NONE) {
            self.states.items[cur].link = 0;
        } else {
            const q = self.states.items[p].next.get(token).?;
            if (self.states.items[p].len + 1 == self.states.items[q].len) {
                self.states.items[cur].link = q;
            } else {
                const clone = try self.addState(self.states.items[p].len + 1,
                    self.states.items[q].link, self.states.items[q].first_pos, q);
                var r = p;
                while (r != NONE and self.states.items[r].next.get(token) == q) {
                    try self.states.items[r].next.put(token, clone);
                    r = self.states.items[r].link;
                }
                self.states.items[q].link = clone;
                self.states.items[cur].link = clone;
            }
        }
        self.last = cur;
        self.dirty = true;
    }

    pub fn extendAll(self: *SuffixAutomaton, tokens: []const u32) !void {
        for (tokens) |t| try self.extend(t);
    }

    /// Merge each state's top-2 end positions into its suffix-link parent.
    /// Links always name a class with a strictly smaller `len`, so sorting by
    /// `len` descending is the topological order that lands every child's set
    /// before its parent merges upward (creation order is NOT — a re-pointed
    /// `q.link = clone` can link to a later-created state). Idempotent where it
    /// re-runs: merges are max-joins and no positions are retracted.
    fn propagate(self: *SuffixAutomaton) !void {
        self.order.shrinkRetainingCapacity(0);
        try self.order.ensureTotalCapacity(self.alloc, self.states.items.len);
        for (0..self.states.items.len) |i| self.order.appendAssumeCapacity(@intCast(i));
        const items = self.states.items;
        std.sort.pdq(u32, self.order.items, items, struct {
            fn byLenDesc(states: []State, a: u32, b: u32) bool {
                return states[a].len > states[b].len;
            }
        }.byLenDesc);
        for (self.order.items) |i| {
            const s = self.states.items[i];
            if (s.link == NONE) continue;
            const parent = &self.states.items[s.link];
            inline for ([2]u32{ s.occ1, s.occ2 }) |pos| {
                if (pos != NONE and pos > parent.occ1) {
                    parent.occ2 = parent.occ1;
                    parent.occ1 = pos;
                } else if (pos != NONE and pos != parent.occ1 and pos > parent.occ2) {
                    parent.occ2 = pos;
                }
            }
        }
        self.dirty = false;
    }

    fn ensurePropagated(self: *SuffixAutomaton) !void {
        if (self.dirty) try self.propagate();
    }

    /// The longest suffix of `query` that occurs anywhere in the committed
    /// stream, with its first/last/previous end positions. Null when no suffix
    /// occurs — i.e. the last token alone never appeared before.
    pub fn longestSuffixMatch(self: *SuffixAutomaton, query: []const u32) !?Occurrence {
        if (query.len == 0 or self.total == 0) return null;
        var v: u32 = 0;
        var l: u32 = 0;
        for (query) |t| {
            while (v != 0 and !self.states.items[v].next.contains(t)) {
                v = self.states.items[v].link;
                l = self.states.items[v].len;
            }
            if (self.states.items[v].next.get(t)) |s| {
                v = s;
                l += 1;
            } else l = 0;
        }
        if (l == 0) return null;
        // The matched string can land mid-class: climb while the link still covers
        // it, so `v` is the class whose endpos positions we report.
        while (l <= self.states.items[self.states.items[v].link].len) v = self.states.items[v].link;
        try self.ensurePropagated();
        const s = self.states.items[v];
        return .{ .len = l, .first_pos = s.first_pos, .last_pos = s.occ1, .prev_pos = s.occ2 };
    }

    /// The draft a match suggests: the tokens immediately following its latest
    /// end position strictly before `before`, capped at `max_draft`. Pass
    /// `committed.len` for `before` to keep the tail's own site out, the way
    /// `PldLookup.findMatch` excludes the query's trailing key. Null when the
    /// query never occurred before `before` or the site has nothing after it.
    pub fn draftAfter(self: *SuffixAutomaton, committed: []const u32, query: []const u32,
        before: u32, max_draft: u32) !?[]const u32 {
        if (max_draft == 0) return null;
        const occ = try self.longestSuffixMatch(query) orelse return null;
        const end = occ.before(@intCast(@min(@as(usize, before), committed.len)));
        if (end == NONE or end == 0) return null;
        const take = @min(@as(usize, max_draft), committed.len - @as(usize, end));
        if (take == 0) return null;
        return committed[@intCast(end)..@as(usize, end) + take];
    }
};

/// Brute-force reference for tests: the true longest suffix of `query` in `s`
/// and all its end positions, found by scanning.
pub fn bruteSuffixOccurrences(alloc: std.mem.Allocator, s: []const u32,
    query: []const u32) !?struct { len: usize, ends: []u32 } {
    var l = @min(query.len, s.len);
    while (l > 0) : (l -= 1) {
        const needle = query[query.len - l ..];
        var ends: std.ArrayList(u32) = .empty;
        var i: usize = 0;
        while (i + l <= s.len) : (i += 1) {
            if (std.mem.eql(u32, s[i .. i + l], needle)) try ends.append(alloc, @intCast(i + l));
        }
        if (ends.items.len > 0) return .{ .len = l, .ends = try ends.toOwnedSlice(alloc) };
        ends.deinit(alloc);
    }
    return null;
}

// ── tests ──

fn build(tokens: []const u32) !SuffixAutomaton {
    var sam = try SuffixAutomaton.init(std.testing.allocator);
    try sam.extendAll(tokens);
    return sam;
}

test "empty automaton and empty query match nothing" {
    var sam = try SuffixAutomaton.init(std.testing.allocator);
    defer sam.deinit();
    try std.testing.expect((try sam.longestSuffixMatch(&.{1})) == null);
    try sam.extendAll(&.{ 1, 2, 3 });
    try std.testing.expect((try sam.longestSuffixMatch(&.{})) == null);
}

test "a novel last token reports no match" {
    var sam = try build(&.{ 1, 2, 3, 4 });
    defer sam.deinit();
    try std.testing.expect((try sam.longestSuffixMatch(&.{9})) == null);
}

test "the longest suffix wins over shorter suffixes" {
    // stream "a b c a b c"; query tail "x a b c": matches "a b c" (len 3), not just "c".
    var sam = try build(&.{ 1, 2, 3, 1, 2, 3 });
    defer sam.deinit();
    const occ = (try sam.longestSuffixMatch(&.{ 9, 1, 2, 3 })).?;
    try std.testing.expectEqual(@as(u32, 3), occ.len);
    try std.testing.expectEqual(@as(u32, 3), occ.first_pos);
    try std.testing.expectEqual(@as(u32, 6), occ.last_pos);
    try std.testing.expectEqual(@as(u32, 3), occ.prev_pos);
}

test "first, last and previous positions of a repeating suffix" {
    // "a b c a b c a b": "a b" ends at 2, 5 and 8; the tail site at 8 is the
    // self-match a caller excludes, leaving 5 as the usable site.
    var sam = try build(&.{ 1, 2, 3, 1, 2, 3, 1, 2 });
    defer sam.deinit();
    const occ = (try sam.longestSuffixMatch(&.{ 1, 2 })).?;
    try std.testing.expectEqual(@as(u32, 2), occ.first_pos);
    try std.testing.expectEqual(@as(u32, 8), occ.last_pos);
    try std.testing.expectEqual(@as(u32, 5), occ.prev_pos);
    try std.testing.expectEqual(@as(u32, 5), occ.before(8));
    try std.testing.expectEqual(@as(u32, 8), occ.before(9));
}

test "a single occurrence has no previous position" {
    var sam = try build(&.{ 1, 2, 3, 4 });
    defer sam.deinit();
    const occ = (try sam.longestSuffixMatch(&.{ 4 })).?;
    try std.testing.expectEqual(@as(u32, 4), occ.last_pos);
    try std.testing.expectEqual(NONE, occ.prev_pos);
    try std.testing.expectEqual(NONE, occ.before(4)); // only the self-site exists
}

test "clone-heavy strings keep correct occurrence positions" {
    // "abcbc" exercises the clone split path; "bc" ends at 3 and 5.
    var sam = try build(&.{ 1, 2, 3, 2, 3 });
    defer sam.deinit();
    const occ = (try sam.longestSuffixMatch(&.{ 2, 3 })).?;
    try std.testing.expectEqual(@as(u32, 2), occ.len);
    try std.testing.expectEqual(@as(u32, 5), occ.last_pos);
    try std.testing.expectEqual(@as(u32, 3), occ.prev_pos);
}

test "late extends are reflected after a query" {
    var sam = try build(&.{ 1, 2 });
    defer sam.deinit();
    try sam.extend(1);
    try sam.extend(2);
    const occ = (try sam.longestSuffixMatch(&.{ 1, 2 })).?;
    try std.testing.expectEqual(@as(u32, 4), occ.last_pos);
    try std.testing.expectEqual(@as(u32, 2), occ.prev_pos);
}

test "draftAfter skips the tail's own site and returns what followed the prior one" {
    // committed "9 1 2 5 6 1 2"; the tail "1 2" repeats the site at 3 whose
    // continuation is [5, 6]; the tail site itself is excluded by `before`.
    var sam = try build(&.{ 9, 1, 2, 5, 6, 1, 2 });
    defer sam.deinit();
    const committed = [_]u32{ 9, 1, 2, 5, 6, 1, 2 };
    const draft = (try sam.draftAfter(&committed, &.{ 1, 2 }, 7, 4)).?;
    // the prior site's continuation is the rest of the stream: [5, 6, 1, 2]
    try std.testing.expectEqualSlices(u32, &.{ 5, 6, 1, 2 }, draft);
    const clipped = (try sam.draftAfter(&committed, &.{ 1, 2 }, 7, 2)).?;
    try std.testing.expectEqualSlices(u32, &.{ 5, 6 }, clipped);
}

test "draftAfter returns null when the only site is the tail" {
    var sam = try build(&.{ 1, 2, 3 });
    defer sam.deinit();
    const committed = [_]u32{ 1, 2, 3 };
    try std.testing.expect((try sam.draftAfter(&committed, &.{ 2, 3 }, 3, 4)) == null);
}

test "before falls back to the oldest site when the bound excludes the top two" {
    // "a b" ends at 2, 6 and 10; a bound under 6 hides the top-2 sites, and
    // first_pos is the only site still usable — an old site beats no draft.
    var sam = try build(&.{ 1, 2, 9, 9, 1, 2, 9, 9, 1, 2 });
    defer sam.deinit();
    const occ = (try sam.longestSuffixMatch(&.{ 1, 2 })).?;
    try std.testing.expectEqual(@as(u32, 10), occ.last_pos);
    try std.testing.expectEqual(@as(u32, 6), occ.prev_pos);
    try std.testing.expectEqual(@as(u32, 2), occ.before(6));
    try std.testing.expectEqual(NONE, occ.before(2));
    const committed = [_]u32{ 1, 2, 9, 9, 1, 2, 9, 9, 1, 2 };
    const draft = (try sam.draftAfter(&committed, &.{ 1, 2 }, 4, 4)).?;
    try std.testing.expectEqualSlices(u32, &.{ 9, 9, 1, 2 }, draft);
}

test "reset clears the stream" {
    var sam = try build(&.{ 1, 2, 3 });
    defer sam.deinit();
    sam.reset();
    try std.testing.expect((try sam.longestSuffixMatch(&.{1})) == null);
    try sam.extend(7);
    const occ = (try sam.longestSuffixMatch(&.{7})).?;
    try std.testing.expectEqual(@as(u32, 1), occ.last_pos);
}

test "random streams agree with the brute-force reference" {
    var rng = std.Random.DefaultPrng.init(0x5a17);
    const r = rng.random();
    var round: usize = 0;
    while (round < 40) : (round += 1) {
        const n = 1 + r.uintLessThan(usize, 300);
        const stream = try std.testing.allocator.alloc(u32, n);
        defer std.testing.allocator.free(stream);
        for (stream) |*t| t.* = r.uintLessThan(u32, 6); // small alphabet: many repeats
        var sam = try build(stream);
        defer sam.deinit();
        var q: usize = 0;
        while (q < 20) : (q += 1) {
            const qlen = 1 + r.uintLessThan(usize, 60);
            const query = try std.testing.allocator.alloc(u32, qlen);
            defer std.testing.allocator.free(query);
            for (query) |*t| t.* = r.uintLessThan(u32, 6);
            const want = try bruteSuffixOccurrences(std.testing.allocator, stream, query);
            defer if (want) |w| std.testing.allocator.free(w.ends);
            const got = try sam.longestSuffixMatch(query);
            if (want == null) {
                try std.testing.expect(got == null);
                continue;
            }
            const w = want.?;
            const occ = got.?;
            try std.testing.expectEqual(@as(u32, @intCast(w.len)), occ.len);
            std.sort.pdq(u32, w.ends, {}, std.sort.asc(u32));
            try std.testing.expectEqual(w.ends[0], occ.first_pos);
            try std.testing.expectEqual(w.ends[w.ends.len - 1], occ.last_pos);
            try std.testing.expectEqual(
                if (w.ends.len > 1) w.ends[w.ends.len - 2] else NONE, occ.prev_pos);
        }
    }
}

test "one hundred thousand tokens build and query without churn" {
    var sam = try SuffixAutomaton.init(std.testing.allocator);
    defer sam.deinit();
    var rng = std.Random.DefaultPrng.init(42);
    const r = rng.random();
    var i: usize = 0;
    while (i < 100_000) : (i += 1) try sam.extend(r.uintLessThan(u32, 150_000));
    var query: [32]u32 = undefined;
    for (&query) |*t| t.* = r.uintLessThan(u32, 150_000);
    _ = try sam.longestSuffixMatch(&query);
    // Repetitive run: an alternating tail must produce a full-length match.
    sam.reset();
    i = 0;
    while (i < 50_000) : (i += 1) try sam.extend(@intCast(i % 2));
    const occ = (try sam.longestSuffixMatch(&.{ 1, 0, 1, 0, 1, 0, 1, 0 })).?;
    try std.testing.expectEqual(@as(u32, 8), occ.len);
    try std.testing.expect(occ.prev_pos != NONE);
}

test "bench: extend and match throughput" {
    var sam = try SuffixAutomaton.init(std.testing.allocator);
    defer sam.deinit();
    var rng = std.Random.DefaultPrng.init(7);
    const r = rng.random();
    const n = 128 * 1024;
    const stream = try std.testing.allocator.alloc(u32, n);
    defer std.testing.allocator.free(stream);
    for (stream) |*t| t.* = r.uintLessThan(u32, 50_000);
    @memcpy(stream[n - 1024 ..], stream[1000..2024]); // a repeated block for lookups to hit

    // io_util.Stopwatch's `boot` clock, inlined: the file stays import-free like pld_index.
    const io = std.Io.Threaded.global_single_threaded.io();
    var mark = std.Io.Timestamp.now(io, .boot);
    try sam.extendAll(stream);
    const build_ns: u64 = @intCast(mark.untilNow(io, .boot).nanoseconds);

    var query: [64]u32 = undefined;
    var hits: usize = 0;
    mark = std.Io.Timestamp.now(io, .boot);
    const rounds = 256;
    var i: usize = 0;
    while (i < rounds) : (i += 1) {
        for (&query) |*t| t.* = stream[r.uintLessThan(usize, n - 64)];
        if (try sam.longestSuffixMatch(&query)) |_| hits += 1;
    }
    const query_ns: u64 = @intCast(mark.untilNow(io, .boot).nanoseconds);
    const nf: f64 = @floatFromInt(n);
    std.debug.print("\nsam: {d} tokens built in {d} ms ({d:.3} ns/token), " ++
        "{d} lookups in {d} ms ({d:.1} us/lookup), {d}/{d} hits, {d} states\n", .{
        n,
        build_ns / std.time.ns_per_ms,
        @as(f64, @floatFromInt(build_ns)) / nf,
        rounds,
        query_ns / std.time.ns_per_ms,
        @as(f64, @floatFromInt(query_ns)) / rounds,
        hits,
        rounds,
        sam.states.items.len,
    });
}
