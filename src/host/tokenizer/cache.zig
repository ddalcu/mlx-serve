//! Per-LoadedModel LRU cache for `chat_mod.formatChat` /
//! `host/engines/prompt.encodeChat` results.
//!
//! Phase 4 #3 win: the long-prompt warm-reuse case spends ~240 ms re-
//! rendering and re-tokenizing a 1813-token prompt on every turn, only to
//! discover the KV cache already has it. The Metal prefill on a full hit
//! is ~30 ms, so tokenize is 7× the actual work. Memoizing the tokenize
//! result over a small LRU drops the second hit to a clone of the cached
//! buffer — sub-millisecond regardless of prompt length.
//!
//! Key derivation is a Wyhash digest over the rendered chat-template
//! inputs:
//!     - per message: role, content
//!     - per tool_call: name + arguments
//!     - tools_json (raw bytes; null contributes a sentinel)
//!     - tool_choice_instruction
//!     - enable_thinking flag
//!     - reasoning_effort string (dsv4 templates render it)
//!     - chat_template_kwargs (model's, request's merged over them)
//! A chat that grew by a turn misses that key: `start` then gives the ids of
//! the longest equal start of an earlier chat's text, cut behind a special token.
//! Image-bearing messages are intentionally excluded — the vision pipeline
//! re-injects per-request token positions and any cache hit there would
//! point at stale token IDs.
//!
//! Thread safety: a single mutex guards entries. HTTP handlers each run
//! on their own thread; lookups + inserts are short (memcpy + map ops),
//! so a coarse-grained lock is fine.

const std = @import("std");
const chat_mod = @import("../chat/chat.zig");
const Tokenizer = @import("../../sdk/tokenizer/tokenizer.zig").Tokenizer;

pub const TokenizeCache = struct {
    allocator: std.mem.Allocator,
    /// Maximum entries kept resident. Past this, the least-recently-used
    /// entry is evicted on the next insert. 0 disables the cache entirely.
    capacity: u32,
    /// `std.Io.Mutex` — the codebase uses this everywhere for cross-thread
    /// locking (HTTP request threads consult the cache while the inference
    /// thread services them). `.init` is the default unlocked state.
    mutex: std.Io.Mutex = .init,
    entries: std.ArrayListUnmanaged(Entry) = .empty,
    /// Monotonic counter; each lookup/insert bumps the matching entry's
    /// `last_used` so LRU eviction is well-defined under any ordering.
    counter: u64 = 0,

    pub const Entry = struct {
        key: u64,
        tokens: []u32,
        /// The rendered chat and its borders; empty for an engine's own tokenizer.
        text: []u8,
        borders: []Tokenizer.Border,
        last_used: u64,

        fn free(self: *Entry, allocator: std.mem.Allocator) void {
            allocator.free(self.tokens);
            allocator.free(self.text);
            allocator.free(self.borders);
        }
    };

    pub fn init(allocator: std.mem.Allocator, capacity: u32) TokenizeCache {
        return .{ .allocator = allocator, .capacity = capacity };
    }

    pub fn deinit(self: *TokenizeCache) void {
        for (self.entries.items) |*e| e.free(self.allocator);
        self.entries.deinit(self.allocator);
    }

    /// Compute the cache key for a chat-template render. Returns null if
    /// any input forbids caching (media on any message).
    pub fn keyFor(
        messages: []const chat_mod.Message,
        tools_json: ?[]const u8,
        tool_choice_instruction: ?[]const u8,
        enable_thinking: bool,
        reasoning_effort: ?[]const u8,
        continue_final: bool,
        template_kwargs: ?[]const u8,
    ) ?u64 {
        for (messages) |m| if (chat_mod.messageHasMedia(m)) return null;
        var h = std.hash.Wyhash.init(0xC0DEC0DE);
        for (messages) |m| {
            h.update(m.role);
            h.update("\x1f"); // unit separator — keeps role/content boundary unambiguous
            h.update(m.content);
            h.update("\x1e"); // record separator
            if (m.tool_call_id) |id| h.update(id);
            h.update("\x1e");
            if (m.reasoning_content) |rc| h.update(rc);
            h.update("\x1e");
            if (m.tool_calls) |tcs| {
                for (tcs) |tc| {
                    h.update(tc.name);
                    h.update("\x1f");
                    h.update(tc.arguments);
                    h.update("\x1f");
                }
            }
            h.update("\x1d"); // group separator between messages
        }
        if (tools_json) |t| h.update(t) else h.update("(no-tools)");
        h.update("\x1e");
        if (tool_choice_instruction) |t| h.update(t) else h.update("(no-tc)");
        h.update("\x1e");
        h.update(if (enable_thinking) "thinking=on" else "thinking=off");
        h.update("\x1e");
        // The effort string changes the rendered prompt for templates that
        // map it (dsv4's high/max preamble) — two requests differing only in
        // effort must not share a cached tokenization.
        if (reasoning_effort) |e| h.update(e) else h.update("(no-effort)");
        h.update("\x1e");
        // A continuation renders the SAME messages into a different prompt —
        // the trailing assistant becomes a prefill instead of history. Without
        // this the two collide in the cache and one of them is served the
        // other's tokens.
        h.update(if (continue_final) "continue=on" else "continue=off");
        h.update("\x1e");
        if (template_kwargs) |k| h.update(k) else h.update("(no-kwargs)");
        return h.final();
    }

    /// Return a freshly-allocated clone of the cached token IDs for `key`,
    /// or null on miss. Caller frees the returned slice.
    pub fn get(self: *TokenizeCache, io: std.Io, key: u64, allocator: std.mem.Allocator) !?[]u32 {
        if (self.capacity == 0) return null;
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        for (self.entries.items) |*e| {
            if (e.key == key) {
                self.counter += 1;
                e.last_used = self.counter;
                return try allocator.dupe(u32, e.tokens);
            }
        }
        return null;
    }

    /// Fills the empty `out` with the ids and borders `text` shares with an entry, up to the last border whose
    /// `reach` bytes behind it (`Tokenizer.borderReach`) are the same too. Leaves it empty when there is none.
    pub fn start(self: *TokenizeCache, io: std.Io, allocator: std.mem.Allocator, text: []const u8, reach: usize, out: *Tokenizer.Encoded) !void {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        var best: []const Tokenizer.Border = &.{};
        var tokens: []const u32 = &.{};
        for (self.entries.items) |*e| {
            const same = std.mem.findDiff(u8, e.text, text) orelse text.len;
            var n = e.borders.len;
            while (n > 0 and e.borders[n - 1].text + reach > same) n -= 1;
            if (n == 0 or (best.len > 0 and best[best.len - 1].text >= e.borders[n - 1].text)) continue;
            best = e.borders[0..n];
            tokens = e.tokens[0..e.borders[n - 1].ids];
        }
        try out.ids.appendSlice(allocator, tokens);
        try out.borders.appendSlice(allocator, best);
    }

    /// Insert a chat's text and `encoded` under `key`, evicting the LRU entry if
    /// at capacity. The cache makes its own copies.
    pub fn put(self: *TokenizeCache, io: std.Io, key: u64, text: []const u8, encoded: *const Tokenizer.Encoded) !void {
        if (self.capacity == 0) return;
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        // Skip if already present (rare race: two requests with same key
        // both miss + both put). Either copy is fine; keep the first.
        for (self.entries.items) |*e| {
            if (e.key == key) {
                self.counter += 1;
                e.last_used = self.counter;
                return;
            }
        }
        const owned = try self.allocator.dupe(u32, encoded.ids.items);
        errdefer self.allocator.free(owned);
        const owned_text = try self.allocator.dupe(u8, text);
        errdefer self.allocator.free(owned_text);
        const borders = try self.allocator.dupe(Tokenizer.Border, encoded.borders.items);
        errdefer self.allocator.free(borders);
        self.counter += 1;
        const entry: Entry = .{ .key = key, .tokens = owned, .text = owned_text, .borders = borders, .last_used = self.counter };
        if (self.entries.items.len >= self.capacity) {
            // Evict LRU. We always have ≥ 1 entry here because capacity ≥ 1.
            var lru_idx: usize = 0;
            var lru_used: u64 = self.entries.items[0].last_used;
            for (self.entries.items, 0..) |*e, i| {
                if (e.last_used < lru_used) {
                    lru_used = e.last_used;
                    lru_idx = i;
                }
            }
            self.entries.items[lru_idx].free(self.allocator);
            self.entries.items[lru_idx] = entry;
        } else try self.entries.append(self.allocator, entry);
    }
};

test "TokenizeCache key stability" {
    const allocator = std.testing.allocator;
    const m1 = [_]chat_mod.Message{
        .{ .role = "user", .content = "hello world" },
    };
    const m2 = [_]chat_mod.Message{
        .{ .role = "user", .content = "hello world" },
    };
    const m3 = [_]chat_mod.Message{
        .{ .role = "user", .content = "hello world!" }, // different content
    };
    const k1 = TokenizeCache.keyFor(&m1, null, null, false, null, false, null).?;
    const k2 = TokenizeCache.keyFor(&m2, null, null, false, null, false, null).?;
    const k3 = TokenizeCache.keyFor(&m3, null, null, false, null, false, null).?;
    try std.testing.expectEqual(k1, k2);
    try std.testing.expect(k1 != k3);
    _ = allocator;
}

test "TokenizeCache key distinguishes assistant reasoning_content" {
    // reasoning_content changes the rendered prompt for templates that
    // persist reasoning across turns (laguna) — two histories differing
    // only in reasoning must not collide on one cached tokenization.
    const m1 = [_]chat_mod.Message{
        .{ .role = "assistant", .content = "4" },
    };
    const m2 = [_]chat_mod.Message{
        .{ .role = "assistant", .content = "4", .reasoning_content = "two plus two is four" },
    };
    const k1 = TokenizeCache.keyFor(&m1, null, null, true, null, false, null).?;
    const k2 = TokenizeCache.keyFor(&m2, null, null, true, null, false, null).?;
    try std.testing.expect(k1 != k2);
}

test "TokenizeCache key distinguishes reasoning_effort" {
    // dsv4 templates render the mapped effort (high/max prepend a preamble) —
    // a request at effort "high" must never hit the tokenization cached for
    // the same messages at the default effort.
    const m = [_]chat_mod.Message{
        .{ .role = "user", .content = "prove it rigorously" },
    };
    const k_default = TokenizeCache.keyFor(&m, null, null, true, null, false, null).?;
    const k_high = TokenizeCache.keyFor(&m, null, null, true, "high", false, null).?;
    const k_max = TokenizeCache.keyFor(&m, null, null, true, "max", false, null).?;
    try std.testing.expect(k_default != k_high);
    try std.testing.expect(k_high != k_max);
}

test "TokenizeCache images null key" {
    const m_img = [_]chat_mod.Message{
        .{ .role = "user", .content = "what's in this?", .images = &[_]chat_mod.ImageData{
            .{ .pixels = "", .width = 8, .height = 8 },
        } },
    };
    try std.testing.expect(TokenizeCache.keyFor(&m_img, null, null, false, null, false, null) == null);
}

test "keyFor: a continuation does not share a key with the same messages as history" {
    // The trailing assistant renders as a PREFILL under continuation and as
    // history without it — same messages, different prompt. Colliding here
    // serves one request the other's tokens.
    const m = [_]chat_mod.Message{
        .{ .role = "user", .content = "count to three" },
        .{ .role = "assistant", .content = "one, two," },
    };
    const plain = TokenizeCache.keyFor(&m, null, null, true, null, false, null).?;
    const cont = TokenizeCache.keyFor(&m, null, null, true, null, true, null).?;
    try std.testing.expect(plain != cont);
}

test "keyFor: template kwargs are part of the key" {
    const m = [_]chat_mod.Message{.{ .role = "user", .content = "hi" }};
    const none = TokenizeCache.keyFor(&m, null, null, true, null, false, null).?;
    const kw = TokenizeCache.keyFor(&m, null, null, true, null, false, "{\"preserve_thinking\":true}").?;
    try std.testing.expect(none != kw);
}

test "TokenizeCache get/put + LRU eviction" {
    // Use the test-driver's io. std.Io.Threaded(.init) is the standard
    // single-threaded test rig that backs the std.Io.Mutex futex.
    var io_impl: std.Io.Threaded = .init(std.testing.allocator, .{});
    defer io_impl.deinit();
    const io = io_impl.io();

    var c = TokenizeCache.init(std.testing.allocator, 2);
    defer c.deinit();
    var a = [_]u32{ 1, 2, 3 };
    var b = [_]u32{ 4, 5, 6 };
    var cc = [_]u32{ 7, 8, 9 };
    try c.put(io, 0xA, "", &.{ .ids = .fromOwnedSlice(&a) });
    try c.put(io, 0xB, "", &.{ .ids = .fromOwnedSlice(&b) });
    // touch A so B is LRU
    if (try c.get(io, 0xA, std.testing.allocator)) |got| std.testing.allocator.free(got);
    try c.put(io, 0xC, "", &.{ .ids = .fromOwnedSlice(&cc) });
    // B evicted, A and C present
    try std.testing.expectEqual(@as(usize, 2), c.entries.items.len);
    const got_a = try c.get(io, 0xA, std.testing.allocator) orelse return error.TestExpectedHit;
    defer std.testing.allocator.free(got_a);
    try std.testing.expectEqualSlices(u32, &a, got_a);
    try std.testing.expect((try c.get(io, 0xB, std.testing.allocator)) == null);
}
