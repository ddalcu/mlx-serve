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
//! Image-bearing messages are intentionally excluded — the vision pipeline
//! re-injects per-request token positions and any cache hit there would
//! point at stale token IDs.
//!
//! Thread safety: a single mutex guards entries. HTTP handlers each run
//! on their own thread; lookups + inserts are short (memcpy + map ops),
//! so a coarse-grained lock is fine.

const std = @import("std");
const chat_mod = @import("../chat/chat.zig");
const PrefixCheckpoint = @import("../../sdk/tokenizer/tokenizer.zig").Tokenizer.PrefixCheckpoint;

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

    /// Minimum rendered byte length to retain prefix checkpoints (4 KB).
    pub const MIN_PREFIX_BYTES: usize = 4096;
    /// Maximum rendered byte length retained per entry (8 MB, ~2.5M tokens).
    pub const MAX_PREFIX_BYTES: usize = 8 * 1024 * 1024;

    pub const PrefixMatch = struct {
        prefix_tokens: []u32,
        prefix_checkpoints: []PrefixCheckpoint,
        byte_off: usize,
        bos_prepended: bool,
    };

    pub const Entry = struct {
        key: u64,
        tokens: []u32,
        last_used: u64,
        /// Optional rendered prompt + sparse checkpoints for bit-exact prefix reuse.
        rendered: ?[]u8 = null,
        checkpoints: ?[]PrefixCheckpoint = null,
        add_bos: bool = false,
        bos_prepended: bool = false,

        fn deinitFields(self: *Entry, allocator: std.mem.Allocator) void {
            allocator.free(self.tokens);
            if (self.rendered) |r| allocator.free(r);
            if (self.checkpoints) |c| allocator.free(c);
        }
    };

    pub fn init(allocator: std.mem.Allocator, capacity: u32) TokenizeCache {
        return .{ .allocator = allocator, .capacity = capacity };
    }

    pub fn deinit(self: *TokenizeCache) void {
        for (self.entries.items) |*e| e.deinitFields(self.allocator);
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

    /// Insert `tokens` under `key`, evicting the LRU entry if at capacity.
    /// The cache makes its own copy of `tokens` — caller retains ownership
    /// of the input slice.
    fn commonPrefixLen(a: []const u8, b: []const u8) usize {
        const n = @min(a.len, b.len);
        var i: usize = 0;
        const step = @sizeOf(usize);
        while (i + step <= n) : (i += step) {
            const va = std.mem.readInt(usize, a[i..][0..step], .little);
            const vb = std.mem.readInt(usize, b[i..][0..step], .little);
            if (va != vb) break;
        }
        while (i < n and a[i] == b[i]) : (i += 1) {}
        return i;
    }

    /// Find the longest safe prefix checkpoint among cached entries whose rendered text
    /// matches `rendered` past `cp.byte_off + margin`. Returns a freshly allocated copy of
    /// the matching prefix token IDs (including any BOS token already prepended) and the
    /// byte offset in `rendered` where tail tokenization resumes.
    pub fn getPrefix(
        self: *TokenizeCache,
        io: std.Io,
        rendered: []const u8,
        add_bos: bool,
        margin: usize,
        allocator: std.mem.Allocator,
    ) !?PrefixMatch {
        if (self.capacity == 0 or rendered.len < MIN_PREFIX_BYTES) return null;
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        var best_idx: ?usize = null;
        var best_cp_count: usize = 0;
        var best_byte: usize = 0;
        var best_tok: usize = 0;
        for (self.entries.items, 0..) |*e, idx| {
            if (e.add_bos != add_bos) continue;
            const prev = e.rendered orelse continue;
            const cps = e.checkpoints orelse continue;
            if (cps.len == 0 or prev.len < 64) continue;
            if (!std.mem.eql(u8, prev[0..64], rendered[0..64])) continue;
            const lcp = commonPrefixLen(prev, rendered);
            if (lcp <= margin or lcp < MIN_PREFIX_BYTES) continue;
            const limit = lcp - margin;
            // Binary search largest checkpoint with byte_off <= limit.
            var lo: usize = 0;
            var hi: usize = cps.len;
            while (lo < hi) {
                const mid = lo + (hi - lo) / 2;
                if (cps[mid].byte_off <= limit) lo = mid + 1 else hi = mid;
            }
            if (lo == 0) continue;
            const cp = cps[lo - 1];
            const tok_off: usize = @as(usize, cp.tok_off) + @as(usize, @intFromBool(e.bos_prepended));
            if (tok_off == 0 or tok_off > e.tokens.len) continue;
            if (cp.byte_off > best_byte) {
                best_idx = idx;
                best_cp_count = lo;
                best_byte = cp.byte_off;
                best_tok = tok_off;
            }
        }
        const idx = best_idx orelse return null;
        self.counter += 1;
        const hit = &self.entries.items[idx];
        hit.last_used = self.counter;
        const prefix_tokens = try allocator.dupe(u32, hit.tokens[0..best_tok]);
        errdefer allocator.free(prefix_tokens);
        const prefix_checkpoints = try allocator.dupe(PrefixCheckpoint, hit.checkpoints.?[0..best_cp_count]);
        return .{
            .prefix_tokens = prefix_tokens,
            .prefix_checkpoints = prefix_checkpoints,
            .byte_off = best_byte,
            .bos_prepended = hit.bos_prepended,
        };
    }

    /// Insert `tokens` under `key`, evicting the LRU entry if at capacity.
    /// The cache makes its own copy of `tokens` — caller retains ownership
    /// of the input slice.
    pub fn put(self: *TokenizeCache, io: std.Io, key: u64, tokens: []const u32) !void {
        return self.putWithPrefix(io, key, tokens, null, null, false, false);
    }

    pub fn putWithPrefix(
        self: *TokenizeCache,
        io: std.Io,
        key: u64,
        tokens: []const u32,
        rendered: ?[]const u8,
        checkpoints: ?[]const PrefixCheckpoint,
        add_bos: bool,
        bos_prepended: bool,
    ) !void {
        if (self.capacity == 0) return;
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        for (self.entries.items) |*e| {
            if (e.key == key) {
                self.counter += 1;
                e.last_used = self.counter;
                return;
            }
        }
        const owned = try self.allocator.dupe(u32, tokens);
        errdefer self.allocator.free(owned);
        const keep_prefix = rendered != null and checkpoints != null and checkpoints.?.len > 0 and
            rendered.?.len >= MIN_PREFIX_BYTES and rendered.?.len <= MAX_PREFIX_BYTES;
        const owned_rendered: ?[]u8 = if (keep_prefix) try self.allocator.dupe(u8, rendered.?) else null;
        errdefer if (owned_rendered) |r| self.allocator.free(r);
        const owned_cps: ?[]PrefixCheckpoint = if (keep_prefix) try self.allocator.dupe(PrefixCheckpoint, checkpoints.?) else null;
        errdefer if (owned_cps) |c| self.allocator.free(c);

        const entry: Entry = .{
            .key = key,
            .tokens = owned,
            .last_used = blk: {
                self.counter += 1;
                break :blk self.counter;
            },
            .rendered = owned_rendered,
            .checkpoints = owned_cps,
            .add_bos = add_bos,
            .bos_prepended = bos_prepended,
        };
        if (self.entries.items.len >= self.capacity) {
            var lru_idx: usize = 0;
            var lru_used: u64 = self.entries.items[0].last_used;
            for (self.entries.items, 0..) |*e, i| {
                if (e.last_used < lru_used) {
                    lru_used = e.last_used;
                    lru_idx = i;
                }
            }
            self.entries.items[lru_idx].deinitFields(self.allocator);
            self.entries.items[lru_idx] = entry;
        } else {
            try self.entries.append(self.allocator, entry);
        }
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
    const a = [_]u32{ 1, 2, 3 };
    const b = [_]u32{ 4, 5, 6 };
    const cc = [_]u32{ 7, 8, 9 };
    try c.put(io, 0xA, &a);
    try c.put(io, 0xB, &b);
    // touch A so B is LRU
    if (try c.get(io, 0xA, std.testing.allocator)) |got| std.testing.allocator.free(got);
    try c.put(io, 0xC, &cc);
    // B evicted, A and C present
    try std.testing.expectEqual(@as(usize, 2), c.entries.items.len);
    const got_a = try c.get(io, 0xA, std.testing.allocator) orelse return error.TestExpectedHit;
    defer std.testing.allocator.free(got_a);
    try std.testing.expectEqualSlices(u32, &a, got_a);
    try std.testing.expect((try c.get(io, 0xB, std.testing.allocator)) == null);
}


test "TokenizeCache prefix reuse: longest match, margin guard, BOS isolation, and leak-free LRU eviction" {
    var io_impl: std.Io.Threaded = .init(std.testing.allocator, .{});
    defer io_impl.deinit();
    const io = io_impl.io();

    var c = TokenizeCache.init(std.testing.allocator, 2);
    defer c.deinit();

    // Build a >4KB rendered string with newline + ASCII-letter boundaries.
    var buf_a = std.ArrayList(u8).empty;
    defer buf_a.deinit(std.testing.allocator);
    for (0..300) |_| try buf_a.appendSlice(std.testing.allocator, "Alpha line with words.\n");
    const prefix_len = buf_a.items.len;
    try buf_a.appendSlice(std.testing.allocator, "Question A: summarize.");

    var buf_b = std.ArrayList(u8).empty;
    defer buf_b.deinit(std.testing.allocator);
    try buf_b.appendSlice(std.testing.allocator, buf_a.items[0..prefix_len]);
    try buf_b.appendSlice(std.testing.allocator, "Question B: compare.");

    const cps = [_]PrefixCheckpoint{
        .{ .byte_off = 2048, .tok_off = 500 },
        .{ .byte_off = @intCast(prefix_len - 23), .tok_off = 1400 },
    };
    const toks = try std.testing.allocator.alloc(u32, 1500);
    defer std.testing.allocator.free(toks);
    for (toks, 0..) |*t, i| t.* = @intCast(i + 1);

    try c.putWithPrefix(io, 0x1, toks, buf_a.items, &cps, false, false);

    // Hit with add_bos=false picks the latest checkpoint with byte_off + margin <= lcp.
    const hit = (try c.getPrefix(io, buf_b.items, false, 16, std.testing.allocator)).?;
    defer std.testing.allocator.free(hit.prefix_tokens);
    defer std.testing.allocator.free(hit.prefix_checkpoints);
    try std.testing.expectEqual(@as(usize, prefix_len - 23), hit.byte_off);
    try std.testing.expectEqual(@as(usize, 1400), hit.prefix_tokens.len);
    try std.testing.expectEqual(@as(usize, 2), hit.prefix_checkpoints.len);
    try std.testing.expectEqualSlices(u32, toks[0..1400], hit.prefix_tokens);

    // Mismatched add_bos declines.
    try std.testing.expect((try c.getPrefix(io, buf_b.items, true, 16, std.testing.allocator)) == null);

    // Margin large enough to push past the second checkpoint falls back to the first.
    const hit2 = (try c.getPrefix(io, buf_b.items, false, 64, std.testing.allocator)).?;
    defer std.testing.allocator.free(hit2.prefix_tokens);
    defer std.testing.allocator.free(hit2.prefix_checkpoints);
    try std.testing.expectEqual(@as(usize, 2048), hit2.byte_off);
    try std.testing.expectEqual(@as(usize, 500), hit2.prefix_tokens.len);

    // Evicting the prefix-bearing entry via LRU frees rendered + checkpoints cleanly.
    const tiny = [_]u32{ 10, 20 };
    try c.put(io, 0x2, &tiny);
    try c.put(io, 0x3, &tiny);
    try std.testing.expect((try c.getPrefix(io, buf_b.items, false, 16, std.testing.allocator)) == null);
}
