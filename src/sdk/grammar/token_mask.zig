//! Token-level mask for grammar-constrained sampling.
//!
//! Given a `Grammar` (current state) and a `TokenBytes` table (decoded bytes for
//! every vocab id), `buildMask` simulates feeding each token's bytes through the
//! grammar and records which tokens would be accepted. The result is a
//! `[vocab_size]bool` slice the sampler uses to mask invalid logits.
//!
//! Performance
//! -----------
//! A step probes only tokens whose first two bytes the grammar can accept
//! (`by_first_single` / `by_first_multi` + `second_off` under `allowedBytes`),
//! and at scalar boundaries quote-free tokens with complete UTF-8 skip the walk.
//! Probed buckets pack their token bytes contiguously into `probe_bytes` in
//! walk order so probing streams linearly instead of chasing `bytes[id]`.
//! The naive full-vocab walk cost up to a second per generated token on a 248k
//! vocabulary.

const std = @import("std");
const grammar_mod = @import("json_grammar.zig");
const Tokenizer = @import("../tokenizer/tokenizer.zig").Tokenizer;

pub const Grammar = grammar_mod.Grammar;

/// Plain JSON-string token entry stored in `TokenBytes.string_plain` (SoA).
pub const PlainToken = struct {
    id: u32,
    /// Unicode scalars this complete UTF-8 token adds.
    chars: u32,
};

/// Probed token entry stored in `TokenBytes.string_other` and
/// `TokenBytes.by_first_multi` (SoA), indexing into `TokenBytes.probe_bytes`.
pub const ProbeToken = struct {
    id: u32,
    off: u32,
    len: u32,
};

/// Decoded byte sequence for every token id in a tokenizer's vocabulary.
/// Built once per server load and reused across all requests.
pub const TokenBytes = struct {
    /// `bytes[id]` is the byte sequence the model would emit when sampling token
    /// `id`. `null` for tokens that have no plain-byte interpretation (special
    /// tokens like BOS/EOS, padding, and chat template tags). The grammar should
    /// never sample a `null`-bytes token while constrained — except for EOS,
    /// which is allowed only when the grammar is complete.
    bytes: []const ?[]const u8,
    /// EOS token id, if known. Allowed only when the grammar's root value is fully parsed.
    eos_id: ?u32,
    /// Contiguous decoded bytes for all probed tokens: `string_other` first,
    /// followed by each `by_first_multi[b]` bucket in `(b, second_byte)` walk order.
    probe_bytes: []const u8,
    /// Single-byte probe-able token ids (non-null, not EOS) grouped by first byte.
    by_first_single: [256][]const u32,
    /// Multi-byte probe-able tokens grouped by first byte and ordered by second
    /// byte, stored in a SoA layout indexing into `probe_bytes`.
    by_first_multi: [256]std.MultiArrayList(ProbeToken).Slice,
    /// `by_first_multi[b]` slice `second_off[b][c]..second_off[b][c + 1]` is the
    /// run of multi-byte tokens with second byte `c` inside bucket `b`.
    second_off: [256][SECOND_BYTES + 1]u32,
    /// Complete UTF-8 tokens without quotes, backslashes or controls,
    /// indexed with precomputed scalar counts.
    string_plain: std.MultiArrayList(PlainToken).Slice,
    /// Maximum `chars` across all entries in `string_plain` (0 when empty).
    max_plain_chars: u32,
    /// The remaining probe-able tokens, walked individually inside a string,
    /// stored in a SoA layout indexing into `probe_bytes`.
    string_other: std.MultiArrayList(ProbeToken).Slice,
    arena: std.heap.ArenaAllocator,

    /// Index `bytes` (which must live in `arena`); takes ownership of the arena.
    pub fn init(arena: std.heap.ArenaAllocator, bytes: []const ?[]const u8, eos_id: ?u32) BuildError!TokenBytes {
        var self: TokenBytes = .{
            .bytes = bytes,
            .eos_id = eos_id,
            .probe_bytes = &.{},
            .by_first_single = @splat(&.{}),
            .by_first_multi = @splat(.empty),
            .second_off = @splat(@splat(0)),
            .string_plain = .empty,
            .max_plain_chars = 0,
            .string_other = .empty,
            .arena = arena,
        };
        errdefer self.arena.deinit();
        const a = self.arena.allocator();

        var single_counts: [256]u32 = @splat(0);
        var n_plain: usize = 0;
        var n_other: usize = 0;
        var total_probe_bytes: u64 = 0;
        for (bytes, 0..) |maybe, id| {
            const b = probeable(maybe, id, eos_id) orelse continue;
            if (b.len == 1) {
                single_counts[b[0]] += 1;
            } else {
                self.second_off[b[0]][@as(usize, b[1]) + 1] += 1;
                total_probe_bytes += b.len;
            }
            if (isStringPlain(b)) {
                n_plain += 1;
            } else {
                n_other += 1;
                total_probe_bytes += b.len;
            }
        }
        const total_probe_len = std.math.cast(u32, total_probe_bytes) orelse return error.OutOfMemory;

        for (&self.second_off) |*offs| {
            var acc: u32 = 0;
            for (offs[1..]) |*slot| {
                acc += slot.*;
                slot.* = acc;
            }
        }

        const probe_buf = try a.alloc(u8, total_probe_len);
        var single_buckets: [256][]u32 = undefined;
        for (&single_buckets, single_counts) |*bucket, n| bucket.* = try a.alloc(u32, n);

        var multi_lists: [256]std.MultiArrayList(ProbeToken) = @splat(.empty);
        for (&multi_lists, self.second_off) |*list, offs| {
            const multi_len = offs[SECOND_BYTES];
            if (multi_len > 0) {
                try list.setCapacity(a, multi_len);
                list.len = multi_len;
            }
        }

        var plain: std.MultiArrayList(PlainToken) = .empty;
        if (n_plain > 0) try plain.setCapacity(a, n_plain);
        var other: std.MultiArrayList(ProbeToken) = .empty;
        if (n_other > 0) try other.setCapacity(a, n_other);

        var single_fill: [256]usize = @splat(0);
        var max_plain_chars: u32 = 0;
        var probe_cursor: u32 = 0;

        for (bytes, 0..) |maybe, id| {
            const b = probeable(maybe, id, eos_id) orelse continue;
            const id32 = std.math.cast(u32, id) orelse return error.OutOfMemory;
            if (b.len == 1) {
                const first_byte = b[0];
                single_buckets[first_byte][single_fill[first_byte]] = id32;
                single_fill[first_byte] += 1;
            } else {
                const first_byte = b[0];
                const second_byte = b[1];
                const pos = self.second_off[first_byte][second_byte];
                self.second_off[first_byte][second_byte] = pos + 1;
                multi_lists[first_byte].items(.id)[pos] = id32;
            }
            if (isStringPlain(b)) {
                var chars: u32 = 0;
                for (b) |c| chars += @intFromBool(c & 0xC0 != 0x80);
                plain.appendAssumeCapacity(.{ .id = id32, .chars = chars });
                if (chars > max_plain_chars) max_plain_chars = chars;
            } else {
                const tok_len: u32 = @intCast(b.len);
                @memcpy(probe_buf[probe_cursor..][0..b.len], b);
                other.appendAssumeCapacity(.{ .id = id32, .off = probe_cursor, .len = tok_len });
                probe_cursor += tok_len;
            }
        }

        for (0..256) |b| {
            std.mem.copyBackwards(u32, self.second_off[b][1 .. SECOND_BYTES + 1], self.second_off[b][0..SECOND_BYTES]);
            self.second_off[b][0] = 0;
            self.by_first_single[b] = single_buckets[b];
            const slice = multi_lists[b].slice();
            const ids = slice.items(.id);
            const offs = slice.items(.off);
            const lens = slice.items(.len);
            for (ids, offs, lens) |id, *off, *len| {
                const tok = bytes[id].?;
                const tok_len: u32 = @intCast(tok.len);
                @memcpy(probe_buf[probe_cursor..][0..tok.len], tok);
                off.* = probe_cursor;
                len.* = tok_len;
                probe_cursor += tok_len;
            }
            self.by_first_multi[b] = slice;
        }
        std.debug.assert(probe_cursor == total_probe_len);

        self.probe_bytes = probe_buf;
        self.string_plain = plain.slice();
        self.max_plain_chars = max_plain_chars;
        self.string_other = other.slice();
        return self;
    }

    pub fn deinit(self: *TokenBytes) void {
        self.arena.deinit();
    }
};

/// Number of distinct second-byte values for multi-byte tokens (`0..255`).
const SECOND_BYTES = 256;

fn probeable(maybe: ?[]const u8, id: usize, eos_id: ?u32) ?[]const u8 {
    const b = maybe orelse return null;
    if (b.len == 0 or (eos_id != null and id == eos_id.?)) return null;
    return b;
}

fn isStringPlain(b: []const u8) bool {
    for (b) |c| if (c == '"' or c == '\\' or c < 0x20) return false;
    return std.unicode.utf8ValidateSlice(b);
}

pub const BuildError = error{OutOfMemory};

/// Precompute the byte sequence for every token id in `tokenizer`.
///
/// For byte-level BPE, this reverses the GPT-2 byte→unicode mapping. For
/// SentencePiece, this swaps `▁` (U+2581) for spaces. Special tokens
/// (BOS/EOS/PAD/chat-template tags) decode to `null`.
pub fn build(gpa: std.mem.Allocator, tokenizer: *const Tokenizer) BuildError!TokenBytes {
    var arena = std.heap.ArenaAllocator.init(gpa);
    var arena_owned = true;
    errdefer if (arena_owned) arena.deinit();
    const a = arena.allocator();

    // Vocab size = max id + 1 (id_to_token may have gaps; treat missing ids as null).
    var max_id: u32 = 0;
    var it = tokenizer.id_to_token.iterator();
    while (it.next()) |entry| {
        if (entry.key_ptr.* > max_id) max_id = entry.key_ptr.*;
    }
    var sit = tokenizer.special_tokens.iterator();
    while (sit.next()) |entry| {
        if (entry.value_ptr.* > max_id) max_id = entry.value_ptr.*;
    }
    const vocab_size: usize = @as(usize, max_id) + 1;

    var bytes = try a.alloc(?[]const u8, vocab_size);
    @memset(bytes, null);

    // Build a set of special-token ids (always null bytes).
    var special_ids: std.AutoHashMapUnmanaged(u32, void) = .empty;
    defer special_ids.deinit(gpa);
    var sit2 = tokenizer.special_tokens.iterator();
    while (sit2.next()) |entry| {
        try special_ids.put(gpa, entry.value_ptr.*, {});
    }

    var tit = tokenizer.id_to_token.iterator();
    while (tit.next()) |entry| {
        const id = entry.key_ptr.*;
        if (special_ids.contains(id)) continue;
        const decoded = decodeSingle(a, tokenizer, id) catch continue;
        bytes[id] = decoded;
    }

    arena_owned = false;
    return TokenBytes.init(arena, bytes, tokenizer.eos_id);
}

fn decodeSingle(arena: std.mem.Allocator, tokenizer: *const Tokenizer, id: u32) ![]const u8 {
    const ids: [1]u32 = .{id};
    // The tokenizer's existing decode handles all three tokenizer types,
    // including byte-level unicode→byte reversal and SentencePiece ▁→space.
    return try tokenizer.decode(arena, &ids, false);
}

pub const MaskResult = struct { allowed: u32, probed: u32 };

/// Build the mask of allowed token ids given the grammar's current state.
///
/// `mask` must be `vocab_size` long; written entries are `true` (allowed) or
/// `false` (forbidden). Returns the allowed count and how many tokens were
/// walked through the grammar to get there.
///
/// Special handling:
///   * EOS token is allowed iff `grammar.isComplete()`.
///   * If `grammar.isDead()`, the entire vocab is permitted (graceful fallback,
///     matching the user-selected `ignore_mask` policy).
pub fn buildMask(
    grammar: *Grammar,
    token_bytes: *const TokenBytes,
    mask: []bool,
) std.mem.Allocator.Error!MaskResult {
    std.debug.assert(mask.len == token_bytes.bytes.len);

    if (grammar.isDead()) {
        @memset(mask, true);
        return .{ .allowed = @intCast(mask.len), .probed = 0 };
    }

    @memset(mask, false);
    var count: u32 = 0;

    if (token_bytes.eos_id) |eos| {
        if (eos < mask.len and grammar.isComplete()) {
            mask[eos] = true;
            count += 1;
        }
    }

    // Outer snapshot — the per-token loop restores from this each iteration so
    // we don't pay for per-byte snap/restore inside the grammar.
    const snap = try grammar.snapshot();
    defer grammar.discardSnapshot(snap);

    var probed: u32 = 0;
    if (grammar.stringBodyRoom()) |room| {
        const ids = token_bytes.string_plain.items(.id);
        if (room >= token_bytes.max_plain_chars) {
            for (ids) |id| mask[id] = true;
            count += @intCast(ids.len);
        } else if (room > 0) {
            const chars = token_bytes.string_plain.items(.chars);
            for (ids, chars) |id, n| {
                const ok = n <= room;
                mask[id] = ok;
                count += @intFromBool(ok);
            }
        }
        const other_ids = token_bytes.string_other.items(.id);
        const other_offs = token_bytes.string_other.items(.off);
        const other_lens = token_bytes.string_other.items(.len);
        for (other_ids, other_offs, other_lens) |id, off, len| {
            probed += 1;
            if (try probeToken(grammar, snap, token_bytes.probe_bytes[off..][0..len])) {
                mask[id] = true;
                count += 1;
            }
        }
    } else {
        // Two-level trie walk: a token is legal only if its first byte is,
        // and then only if its second byte is legal in the state the first
        // byte leaves behind. Single-byte tokens are decided by the first
        // level alone.
        const first = try grammar.allowedBytes();
        for (0..256) |b| {
            if (!first.contains(@intCast(b))) continue;
            const singles = token_bytes.by_first_single[b];
            for (singles) |id| mask[id] = true;
            count += @intCast(singles.len);
            const multi = token_bytes.by_first_multi[b];
            if (multi.len == 0) continue;
            try grammar.restoreFrom(snap);
            _ = try grammar.acceptByteFast(@intCast(b));
            const second = try grammar.allowedBytes();
            const ids = multi.items(.id);
            const offs = multi.items(.off);
            const lens = multi.items(.len);
            const sec_off = token_bytes.second_off[b];
            for (0..SECOND_BYTES) |c| {
                if (!second.contains(@intCast(c))) continue;
                const lo = sec_off[c];
                const hi = sec_off[c + 1];
                for (ids[lo..hi], offs[lo..hi], lens[lo..hi]) |id, off, len| {
                    probed += 1;
                    if (try probeToken(grammar, snap, token_bytes.probe_bytes[off..][0..len])) {
                        mask[id] = true;
                        count += 1;
                    }
                }
            }
        }
    }

    try grammar.restoreFrom(snap);
    return .{ .allowed = count, .probed = probed };
}

fn probeToken(grammar: *Grammar, snap: Grammar.Snapshot, bytes: []const u8) !bool {
    try grammar.restoreFrom(snap);
    for (bytes) |b| {
        if (!try grammar.acceptByteFast(b)) return false;
    }
    return true;
}

// ── Tests ─────────────────────────────────────────────────────────────────────

const testing = std.testing;
const schema_mod = @import("json_schema.zig");

fn parseSchema(gpa: std.mem.Allocator, src: []const u8) !grammar_mod.Schema {
    const v = try std.json.parseFromSlice(std.json.Value, gpa, src, .{});
    defer v.deinit();
    return schema_mod.parse(gpa, v.value);
}

test "buildMask: only valid first bytes are allowed for object schema" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"name":{"type":"string"}},"required":["name"]}
    );
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();

    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    const a = arena.allocator();

    // Vocab: 0={, 1=[, 2="hello", 3=" ", 4=EOS
    const vocab: [5]?[]const u8 = .{
        try a.dupe(u8, "{"),
        try a.dupe(u8, "["),
        try a.dupe(u8, "\"hello\""),
        try a.dupe(u8, " "),
        null, // EOS
    };
    var tb = try TokenBytes.init(arena, &vocab, 4);
    defer tb.deinit();

    var mask: [5]bool = undefined;
    const count = (try buildMask(&g, &tb, &mask)).allowed;

    try testing.expect(mask[0]); // `{` is the start of the object
    try testing.expect(!mask[1]); // `[` not allowed
    try testing.expect(!mask[2]); // `"hello"` not allowed (string, but root is object)
    try testing.expect(!mask[3]); // no whitespace before value
    try testing.expect(!mask[4]); // EOS not allowed; grammar is incomplete
    try testing.expectEqual(@as(u32, 1), count);
}

test "buildMask: EOS is allowed when grammar is complete" {
    var schema = try parseSchema(testing.allocator, "{\"type\":\"boolean\"}");
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();

    _ = try g.acceptByte('t');
    _ = try g.acceptByte('r');
    _ = try g.acceptByte('u');
    _ = try g.acceptByte('e');
    try testing.expect(g.isComplete());

    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    const a = arena.allocator();

    const vocab: [3]?[]const u8 = .{
        try a.dupe(u8, "x"),
        try a.dupe(u8, " "),
        null, // EOS
    };
    var tb = try TokenBytes.init(arena, &vocab, 2);
    defer tb.deinit();

    var mask: [3]bool = undefined;
    _ = try buildMask(&g, &tb, &mask);

    try testing.expect(!mask[0]); // garbage byte rejected
    try testing.expect(!mask[1]); // no trailing whitespace
    try testing.expect(mask[2]); // EOS allowed because root is accepted
}

test "buildMask: rejects multi-byte tokens that violate schema" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"name":{"type":"string"}},"required":["name"],"additionalProperties":false}
    );
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    _ = try g.acceptByte('{');

    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    const a = arena.allocator();

    const vocab: [3]?[]const u8 = .{
        try a.dupe(u8, "\"name"), // valid: starts the only key
        try a.dupe(u8, "\"foo"), // invalid: `f` doesn't start any property
        try a.dupe(u8, "}"), // invalid: required `name` not yet seen
    };
    var tb = try TokenBytes.init(arena, &vocab, null);
    defer tb.deinit();

    var mask: [3]bool = undefined;
    _ = try buildMask(&g, &tb, &mask);

    try testing.expect(mask[0]);
    try testing.expect(!mask[1]);
    try testing.expect(!mask[2]);
}

test "buildMask: dead grammar permits everything (graceful fallback)" {
    var schema = try parseSchema(testing.allocator, "{\"type\":\"boolean\"}");
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();

    // Force a dead state by feeding garbage that doesn't match.
    g.dead = true;

    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    const a = arena.allocator();

    const vocab: [3]?[]const u8 = .{
        try a.dupe(u8, "anything"),
        try a.dupe(u8, "[]"),
        try a.dupe(u8, "garbage"),
    };
    var tb = try TokenBytes.init(arena, &vocab, null);
    defer tb.deinit();

    var mask: [3]bool = undefined;
    const count = (try buildMask(&g, &tb, &mask)).allowed;

    try testing.expect(mask[0]);
    try testing.expect(mask[1]);
    try testing.expect(mask[2]);
    try testing.expectEqual(@as(u32, 3), count);
}

/// Reference: the naive full-vocabulary walk the fast path must agree with.
fn bruteMask(grammar: *Grammar, tb: *const TokenBytes, mask: []bool) !void {
    @memset(mask, false);
    if (grammar.isDead()) {
        @memset(mask, true);
        return;
    }
    if (tb.eos_id) |eos| mask[eos] = grammar.isComplete();
    const snap = try grammar.snapshot();
    defer grammar.discardSnapshot(snap);
    for (tb.bytes, 0..) |maybe, id| {
        const bytes = maybe orelse continue;
        if (bytes.len == 0) continue;
        if (tb.eos_id) |eos| if (id == eos) continue;
        try grammar.restoreFrom(snap);
        var ok = true;
        for (bytes) |b| {
            if (!try grammar.acceptByteFast(b)) {
                ok = false;
                break;
            }
        }
        mask[id] = ok;
    }
    try grammar.restoreFrom(snap);
}

/// A vocabulary shaped like a byte-level BPE: every single byte, JSON
/// fragments, escapes, and deterministic multi-byte junk.
fn syntheticVocab(a: std.mem.Allocator) ![]?[]const u8 {
    var list: std.ArrayList(?[]const u8) = .empty;
    for (0..256) |b| try list.append(a, try a.dupe(u8, &[_]u8{@intCast(b)}));
    const frags = [_][]const u8{
        "{\"",     "\"name\"", "\":",     "\": \"", "\", \"", "\"}",    "}",  "],",  "[\"",  "\\\"", "\\n",  "\\u00", "12",  "3.5", "-7",
        "true",    "false",    "null",    "ab",     "hello",  " world",
        "ción",
        "日本",
        "\"age\"", "\"tags\"", "\"red\"", "red",    "blue",   "e+3",    "0.", ",\"", "\n  ", "a\"b", "\"\"", "\t",    "x\\",
    };
    for (frags) |f| try list.append(a, try a.dupe(u8, f));
    var seed: u32 = 0x9e3779b9;
    for (0..1500) |_| {
        seed = seed *% 1664525 +% 1013904223;
        const len = 2 + (seed >> 28) % 4;
        const buf = try a.alloc(u8, len);
        for (buf) |*c| {
            seed = seed *% 1664525 +% 1013904223;
            c.* = @intCast(0x20 + (seed >> 24) % 0x5f);
        }
        try list.append(a, buf);
    }
    try list.append(a, null); // EOS
    return list.toOwnedSlice(a);
}

test "buildMask: the fast path agrees with the full walk at every byte of a document" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"name":{"type":"string","maxLength":12},"age":{"type":"integer"},
        \\ "tags":{"type":"array","items":{"type":"string"}},"color":{"enum":["red","blue"]}},
        \\ "required":["name","age","tags","color"],"additionalProperties":false}
    );
    defer schema.deinit();
    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();

    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    const vocab = try syntheticVocab(arena.allocator());
    var tb = try TokenBytes.init(arena, vocab, @intCast(vocab.len - 1));
    defer tb.deinit();

    const fast = try testing.allocator.alloc(bool, vocab.len);
    defer testing.allocator.free(fast);
    const brute = try testing.allocator.alloc(bool, vocab.len);
    defer testing.allocator.free(brute);

    const doc = "{\"name\":\"a\\\"b \\u00e9\",\"age\":-12,\"tags\":[\"x\",\"日本\"],\"color\":\"blue\"}";
    for (doc, 0..) |byte, i| {
        _ = try buildMask(&g, &tb, fast);
        try bruteMask(&g, &tb, brute);
        for (fast, brute, 0..) |f, b, id| {
            if (f != b) {
                std.debug.print("mismatch at doc[{d}] token {d} {s}: fast={} brute={}\n", .{ i, id, vocab[id].?, f, b });
                return error.MaskMismatch;
            }
        }
        try testing.expect(try g.acceptByte(byte));
    }
    try testing.expect(g.isComplete());
}

test "buildMask: a step walks only tokens that can start in the current state" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"name":{"type":"string"}},"required":["name"],"additionalProperties":false}
    );
    defer schema.deinit();
    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();

    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    const vocab = try syntheticVocab(arena.allocator());
    var tb = try TokenBytes.init(arena, vocab, @intCast(vocab.len - 1));
    defer tb.deinit();
    const mask = try testing.allocator.alloc(bool, vocab.len);
    defer testing.allocator.free(mask);

    // Structural state: only `{` can start a token.
    var r = try buildMask(&g, &tb, mask);
    try testing.expect(r.probed < 64);
    // String body: the quote-free majority is admitted without a walk.
    for ("{\"name\":\"he") |b| try testing.expect(try g.acceptByte(b));
    r = try buildMask(&g, &tb, mask);
    try testing.expect(r.probed <= tb.string_other.len);
    try testing.expect(r.allowed > tb.string_plain.len);
}

test "TokenBytes SoA layout and bounded/unbounded/edge-bucket parity with bruteMask" {
    const a = testing.allocator;

    // 1. Verify probe_bytes layout, second_off monotonicity, and max_plain_chars on syntheticVocab.
    {
        var arena = std.heap.ArenaAllocator.init(a);
        const vocab = try syntheticVocab(arena.allocator());
        var tb = try TokenBytes.init(arena, vocab, @intCast(vocab.len - 1));
        defer tb.deinit();

        var expected_max: u32 = 0;
        for (tb.string_plain.items(.id), tb.string_plain.items(.chars)) |id, chars| {
            var n: u32 = 0;
            for (tb.bytes[id].?) |c| n += @intFromBool(c & 0xC0 != 0x80);
            try testing.expectEqual(n, chars);
            expected_max = @max(expected_max, chars);
        }
        try testing.expectEqual(expected_max, tb.max_plain_chars);

        var cursor: u32 = 0;
        for (tb.string_other.items(.id), tb.string_other.items(.off), tb.string_other.items(.len)) |id, off, len| {
            try testing.expectEqual(cursor, off);
            try testing.expectEqualSlices(u8, tb.bytes[id].?, tb.probe_bytes[off..][0..len]);
            cursor += len;
        }
        for (0..256) |b| {
            const multi = tb.by_first_multi[b];
            const offs = tb.second_off[b];
            try testing.expectEqual(@as(u32, @intCast(multi.len)), offs[SECOND_BYTES]);
            for (0..SECOND_BYTES) |c| {
                for (multi.items(.id)[offs[c]..offs[c + 1]], multi.items(.off)[offs[c]..offs[c + 1]], multi.items(.len)[offs[c]..offs[c + 1]]) |id, off, len| {
                    try testing.expectEqual(cursor, off);
                    try testing.expectEqualSlices(u8, tb.bytes[id].?, tb.probe_bytes[off..][0..len]);
                    cursor += len;
                }
            }
        }
        try testing.expectEqual(tb.probe_bytes.len, @as(usize, cursor));

        // 2. Bounded maxLength room crossing max_plain_chars boundary matches bruteMask.
        const fast = try a.alloc(bool, vocab.len);
        defer a.free(fast);
        const brute = try a.alloc(bool, vocab.len);
        defer a.free(brute);
        for ([_]u32{ 1, 2, tb.max_plain_chars, tb.max_plain_chars + 2 }) |max_len| {
            var buf: [64]u8 = undefined;
            const src = try std.fmt.bufPrint(&buf, "{{\"type\":\"string\",\"maxLength\":{d}}}", .{max_len});
            var schema = try parseSchema(a, src);
            defer schema.deinit();
            var g = try Grammar.init(a, &schema);
            defer g.deinit();
            try testing.expect(try g.acceptByte('"'));
            for (0..max_len + 1) |step| {
                _ = try buildMask(&g, &tb, fast);
                try bruteMask(&g, &tb, brute);
                try testing.expectEqualSlices(bool, brute, fast);
                if (step < max_len) try testing.expect(try g.acceptByte('x'));
            }
        }
    }

    // 3. Empty/single-only/multi-only/duplicate buckets and empty string_plain match bruteMask.
    {
        var arena = std.heap.ArenaAllocator.init(a);
        const aa = arena.allocator();
        const pieces = [_]?[]const u8{ "{", "{", "\"a\":", "\"", "true", "true", "tr", "}", "\\n", "", null };
        const vocab = try aa.alloc(?[]const u8, pieces.len);
        for (pieces, 0..) |p, i| vocab[i] = if (p) |s| try aa.dupe(u8, s) else null;
        var tb = try TokenBytes.init(arena, vocab, pieces.len - 1);
        defer tb.deinit();

        var schema = try parseSchema(a, "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"boolean\"}},\"required\":[\"a\"]}");
        defer schema.deinit();
        var g = try Grammar.init(a, &schema);
        defer g.deinit();
        var fast: [pieces.len]bool = undefined;
        var brute: [pieces.len]bool = undefined;
        for ("{\"a\":true}") |byte| {
            _ = try buildMask(&g, &tb, &fast);
            try bruteMask(&g, &tb, &brute);
            try testing.expectEqualSlices(bool, &brute, &fast);
            try testing.expect(try g.acceptByte(byte));
        }
    }
}

test "buildMask: maxLength counts characters, a byte-split one included" {
    var schema = try parseSchema(testing.allocator, "{\"type\":\"string\",\"maxLength\":3}");
    defer schema.deinit();
    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    const a = arena.allocator();
    // 0 "ab" + a lead byte, 1 the rest of that character, 2 a quote, 3 three characters, 4 "x", 5 EOS
    const vocab = [_]?[]const u8{
        try a.dupe(u8, "ab\xe6"),
        try a.dupe(u8, "\x97\xa5"),
        try a.dupe(u8, "\""),
        try a.dupe(u8, "\xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e"),
        try a.dupe(u8, "x"),
        try a.dupe(u8, "</s>"),
    };
    var tb = try TokenBytes.init(arena, &vocab, 5);
    defer tb.deinit();
    var mask: [vocab.len]bool = undefined;
    _ = try g.acceptByte('"');
    _ = try buildMask(&g, &tb, &mask);
    try testing.expect(mask[3]);
    for ("ab\xe6") |b| try testing.expect(try g.acceptByte(b));
    _ = try buildMask(&g, &tb, &mask);
    try testing.expectEqualSlices(bool, &.{ false, true, false, false, false, false }, &mask);
    // The third character is complete: only the quote is left, a stray continuation byte included.
    for ("\x97\xa5") |b| try testing.expect(try g.acceptByte(b));
    _ = try buildMask(&g, &tb, &mask);
    try testing.expectEqualSlices(bool, &.{ false, false, true, false, false, false }, &mask);
}

test "buildMask: raw and escaped scalar tokens respect length and split boundaries" {
    const a = testing.allocator;
    var schema = try parseSchema(a, "{\"type\":[\"null\",\"string\"],\"minLength\":1,\"maxLength\":1}");
    defer schema.deinit();
    var arena = std.heap.ArenaAllocator.init(a);
    const pieces = [_]?[]const u8{
        "x",
        "😀",
        "\\uD83D\\uDE00",
        "\\uD83D",
        "\\uDE00",
        "\"",
        "\xf0",
        "\x9f\x98\x80",
        "\xed\xa0\x80",
        "\\uD83D\\n",
        "\\n",
        "x\xf0",
    };
    const vocab = try arena.allocator().dupe(?[]const u8, &pieces);
    var tb = try TokenBytes.init(arena, vocab, null);
    defer tb.deinit();

    for ([_]struct { prefix: []const u8, expected: [pieces.len]bool }{
        .{ .prefix = "\"", .expected = .{ true, true, true, true, false, false, true, false, false, false, true, false } },
        .{ .prefix = "\"\xf0", .expected = .{ false, false, false, false, false, false, false, true, false, false, false, false } },
        .{ .prefix = "\"\\uD83D", .expected = .{ false, false, false, false, true, false, false, false, false, false, false, false } },
        .{ .prefix = "\"\\uD83D\\uDE00", .expected = .{ false, false, false, false, false, true, false, false, false, false, false, false } },
    }) |case| {
        var g = try Grammar.init(a, &schema);
        defer g.deinit();
        for (case.prefix) |byte| try testing.expect(try g.acceptByte(byte));
        var fast: [pieces.len]bool = undefined;
        var brute: [pieces.len]bool = undefined;
        _ = try buildMask(&g, &tb, &fast);
        try bruteMask(&g, &tb, &brute);
        try testing.expectEqualSlices(bool, &case.expected, &brute);
        try testing.expectEqualSlices(bool, &case.expected, &fast);
    }
}
