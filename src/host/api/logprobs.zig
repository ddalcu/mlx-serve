//! StreamLogprobs; logprob formatting

const std = @import("std");
const tokenizer_mod = @import("../../sdk/tokenizer/tokenizer.zig");
const request_mod = @import("../../sdk/request/request.zig");
const json_text = @import("../../sdk/util/json_text.zig");
const Stream = @import("../engines/stream.zig").Stream;
const Tokenizer = tokenizer_mod.Tokenizer;

/// Streaming-side logprobs accumulator.
///
/// The generator produces one entry per token; the SSE side emits chunks on
/// its own cadence — the think gate and tool detection buffer many tokens into
/// one delta, and some tokens produce no chunk at all. So entries are drained
/// against a high-water mark rather than paired 1:1 with chunks, and each is
/// shipped EXACTLY once: a delta cannot be retracted, so a re-send is as wrong
/// as a drop.
///
/// Entries are BORROWED from the stream, which owns each `top_logprobs`
/// allocation and frees it when it is released. Nothing here frees them.
pub const StreamLogprobs = struct {
    allocator: std.mem.Allocator,
    tok: *const Tokenizer,
    stream: ?*Stream,
    enabled: bool,
    /// High-water mark in the stream's buffer (what we have copied out).
    cursor: usize = 0,
    /// How many entries have already ridden a chunk.
    emitted: usize = 0,
    ids: std.ArrayList(u32) = .empty,
    /// Decoded byte length of each noted token, so a byte offset in the
    /// generated text converts to a token index WITHOUT re-decoding and without
    /// depending on how far entry publication has lagged behind `ids`.
    lens: std.ArrayList(usize) = .empty,
    /// Total decoded bytes noted so far — the generation's length.
    bytes_noted: usize = 0,
    /// Decoded bytes the stream has SENT: a stop-string hold keeps a token's
    /// bytes back and a stop cut drops them, and the entry goes with the bytes
    /// (`sentTokens`). A trailing incomplete UTF-8 sequence (`carry`) is the
    /// stream's own buffering, not a hold, so its token still counts.
    bytes_sent: usize = 0,
    carry: usize = 0,
    entries: std.ArrayList(request_mod.LogprobResult) = .empty,
    /// Scratch a token decodes into for its length; capacity survives across notes.
    scratch: std.ArrayList(u8) = .empty,
    /// The last rendered JSON, owned here and freed on the next drain — the
    /// caller passes it straight into a chunk and never sees the lifetime.
    rendered: ?[]const u8 = null,
    /// `/v1/completions` takes the LEGACY shape (four parallel arrays) rather
    /// than chat's list, and its `text_offset` indexes the whole completion —
    /// so the running base has to survive across chunks.
    legacy: bool = false,
    text_offset: usize = 0,

    pub fn deinit(self: *StreamLogprobs) void {
        if (self.rendered) |r| self.allocator.free(r);
        self.ids.deinit(self.allocator);
        self.lens.deinit(self.allocator);
        self.entries.deinit(self.allocator);
        self.scratch.deinit(self.allocator);
    }

    /// Record the id of a token the loop just consumed. The id is what renders
    /// the `token`/`bytes` fields; the logprob values arrive separately.
    pub fn note(self: *StreamLogprobs, id: u32) !void {
        if (!self.enabled) return;
        try self.ids.append(self.allocator, id);
        self.scratch.clearRetainingCapacity();
        self.tok.decodeAppend(self.allocator, id, &self.scratch) catch self.scratch.clearRetainingCapacity();
        try self.lens.append(self.allocator, self.scratch.items.len);
        self.bytes_noted += self.scratch.items.len;
    }

    pub fn sent(self: *StreamLogprobs, n: usize, carry: usize) void {
        self.bytes_sent += n;
        self.carry = carry;
    }

    /// Drop the entries for tokens whose bytes never reach the client.
    ///
    /// `logprobs.content` describes `message.content`, and the think gate cuts
    /// the reasoning block out of the stream — so without this the entries
    /// shipped alongside the answer were the model's *thinking*. `tail` is the
    /// gate's buffer (always a suffix of the generation, since it is only ever
    /// cleared wholesale) and `content` the part of it that survives.
    ///
    /// Indexes `ids`/`lens`, which are complete, rather than the pending
    /// window — a token whose logprob has not been published yet still has a
    /// length, so a lagging publisher cannot skew the boundary.
    pub fn skipToContent(self: *StreamLogprobs, tail: []const u8, content: []const u8) void {
        if (!self.enabled or content.len == 0) return;
        const base = @intFromPtr(tail.ptr);
        const cptr = @intFromPtr(content.ptr);
        const off_in_tail = if (cptr >= base and cptr + content.len <= base + tail.len)
            cptr - base
        else
            std.mem.indexOf(u8, tail, content) orelse return;
        if (self.bytes_noted < tail.len) return;
        const abs = self.bytes_noted - tail.len + off_in_tail;

        var off: usize = 0;
        for (self.lens.items, 0..) |len, i| {
            // A token straddling the boundary put bytes into content, so it is
            // the first content token rather than the last reasoning one.
            if (off + len > abs) {
                if (i > self.emitted) self.emitted = i;
                return;
            }
            off += len;
        }
        self.emitted = self.ids.items.len;
    }

    /// Retire every pending entry unshipped — the turn produced no content, so
    /// nothing pending describes text the client received.
    pub fn dropPending(self: *StreamLogprobs) void {
        if (!self.enabled) return;
        self.emitted = self.ids.items.len;
    }

    /// Render everything new, or null when logprobs weren't requested or
    /// nothing has landed since the last chunk.
    pub fn take(self: *StreamLogprobs) !?[]const u8 {
        if (!self.enabled) return null;
        if (self.rendered) |r| {
            self.allocator.free(r);
            self.rendered = null;
        }
        const src = self.stream orelse return null;
        self.cursor = try src.copyLogprobsFrom(self.allocator, self.cursor, &self.entries);
        // An id with no entry yet (or the reverse) is a partially published
        // token — hold it for the next chunk rather than shipping a half pair;
        // so is one whose bytes a stop-string hold has not released.
        const avail = @min(@min(self.ids.items.len, self.entries.items.len), sentTokens(self.lens.items, self.bytes_sent + self.carry));
        if (avail <= self.emitted) return null;
        const ids = self.ids.items[self.emitted..avail];
        const lps = self.entries.items[self.emitted..avail];
        const json = if (self.legacy)
            try formatCompletionsLogprobs(self.allocator, self.tok, ids, lps, false, &self.text_offset)
        else
            try formatLogprobsObject(self.allocator, self.tok, ids, lps);
        self.emitted = avail;
        self.rendered = json;
        return json;
    }
};

/// How many leading tokens of `lens` are wholly inside the first `bytes_sent` bytes.
fn sentTokens(lens: []const usize, bytes_sent: usize) usize {
    var acc: usize = 0;
    for (lens, 0..) |len, i| {
        if (acc + len > bytes_sent) return i;
        acc += len;
    }
    return lens.len;
}

/// A logprob as a JSON number: JSON has no NaN or infinity, so NaN is `null` and -inf OpenAI's -9999.
fn jsonLogprob(num: *[48]u8, v: f32) []const u8 {
    if (std.math.isNan(v) or v == std.math.inf(f32)) return "null";
    return std.fmt.bufPrint(num, "{d:.6}", .{@max(v, -9999)}) catch unreachable;
}

/// Append logprobs JSON for a single token (for both streaming and non-streaming).
/// Emits a string like: {"token":"hello","logprob":-1.23,"bytes":[104,101],"top_logprobs":[...]}
/// `scratch` holds the decoded token; it is cleared before every decode.
fn appendTokenLogprob(
    allocator: std.mem.Allocator,
    tok: *const Tokenizer,
    token_id: u32,
    logprob: f32,
    top_logprobs: []const request_mod.TokenLogprob,
    out: *std.ArrayList(u8),
    scratch: *std.ArrayList(u8),
) !void {
    var num: [48]u8 = undefined;
    try out.appendSlice(allocator, "{\"token\":");
    try appendDecodedToken(allocator, tok, token_id, out, scratch);
    try out.appendSlice(allocator, ",\"logprob\":");
    try out.appendSlice(allocator, jsonLogprob(&num, logprob));
    try out.appendSlice(allocator, ",\"bytes\":");
    try appendByteList(allocator, out, scratch.items);
    try out.appendSlice(allocator, ",\"top_logprobs\":[");
    for (top_logprobs, 0..) |tlp, i| {
        if (i > 0) try out.append(allocator, ',');
        try out.appendSlice(allocator, "{\"token\":");
        try appendDecodedToken(allocator, tok, tlp.token_id, out, scratch);
        try out.appendSlice(allocator, ",\"logprob\":");
        try out.appendSlice(allocator, jsonLogprob(&num, tlp.logprob));
        try out.appendSlice(allocator, ",\"bytes\":");
        try appendByteList(allocator, out, scratch.items);
        try out.append(allocator, '}');
    }
    try out.appendSlice(allocator, "]}");
}

/// Decode `token_id` into `scratch` and append it to `out` as a JSON string.
fn appendDecodedToken(
    allocator: std.mem.Allocator,
    tok: *const Tokenizer,
    token_id: u32,
    out: *std.ArrayList(u8),
    scratch: *std.ArrayList(u8),
) !void {
    scratch.clearRetainingCapacity();
    try tok.decodeAppend(allocator, token_id, scratch);
    try json_text.appendJsonString(allocator, out, scratch.items);
}

/// Append `[b1,b2,...]` — the token's exact decoded bytes.
fn appendByteList(allocator: std.mem.Allocator, out: *std.ArrayList(u8), bytes: []const u8) !void {
    try out.append(allocator, '[');
    var num: [4]u8 = undefined;
    for (bytes, 0..) |b, i| {
        if (i > 0) try out.append(allocator, ',');
        const s = std.fmt.bufPrint(&num, "{d}", .{b}) catch unreachable;
        try out.appendSlice(allocator, s);
    }
    try out.append(allocator, ']');
}

/// A token as the legacy shape spells it: a fragment that is not whole UTF-8 is `bytes:\xNN...` (OpenAI's form), as
/// U+FFFD for each would repeat a `top_logprobs` key and drop all but one alternative.
fn appendLegacyToken(allocator: std.mem.Allocator, out: *std.ArrayList(u8), text: []const u8) !void {
    if (std.unicode.utf8ValidateSlice(text)) return json_text.appendJsonString(allocator, out, text);
    try out.appendSlice(allocator, "\"bytes:");
    for (text) |b| try out.print(allocator, "\\\\x{x:0>2}", .{b});
    try out.append(allocator, '"');
}

/// Build the LEGACY `/v1/completions` logprobs object — a different shape from
/// chat's: four parallel arrays (`tokens`, `token_logprobs`, `top_logprobs`,
/// `text_offset`), with `top_logprobs` a map from token text to logprob.
/// `text_offset` is the byte offset of each token within the completion text,
/// which is what a FIM client uses to align alternatives with the buffer.
/// `offset_base` is READ and ADVANCED: `text_offset` indexes into the whole
/// completion, so a streaming caller emitting one chunk per token has to carry
/// the running total across calls. Non-streaming passes a local zero.
pub fn formatCompletionsLogprobs(
    allocator: std.mem.Allocator,
    tok: *const Tokenizer,
    token_ids: []const u32,
    logprobs: []const request_mod.LogprobResult,
    /// Echo: the first token has no logprob (`null`), so `logprobs[i]` belongs to token i + 1.
    null_first: bool,
    offset_base: *usize,
) ![]const u8 {
    var toks = std.ArrayList(u8).empty;
    defer toks.deinit(allocator);
    var lps = std.ArrayList(u8).empty;
    defer lps.deinit(allocator);
    var tops = std.ArrayList(u8).empty;
    defer tops.deinit(allocator);
    var offs = std.ArrayList(u8).empty;
    defer offs.deinit(allocator);
    var scratch = std.ArrayList(u8).empty;
    defer scratch.deinit(allocator);
    try toks.appendSlice(allocator, "[");
    try lps.appendSlice(allocator, "[");
    try tops.appendSlice(allocator, "[");
    try offs.appendSlice(allocator, "[");

    var offset: usize = offset_base.*;
    const lead: usize = @intFromBool(null_first);
    const count = @min(token_ids.len, logprobs.len + lead);
    for (0..count) |i| {
        if (i > 0) {
            try toks.appendSlice(allocator, ",");
            try lps.appendSlice(allocator, ",");
            try tops.appendSlice(allocator, ",");
            try offs.appendSlice(allocator, ",");
        }
        scratch.clearRetainingCapacity();
        try tok.decodeAppend(allocator, token_ids[i], &scratch);
        try appendLegacyToken(allocator, &toks, scratch.items);

        var num: [48]u8 = undefined;
        try offs.appendSlice(allocator, try std.fmt.bufPrint(&num, "{d}", .{offset}));
        offset += scratch.items.len;
        if (i < lead) {
            try lps.appendSlice(allocator, "null");
            try tops.appendSlice(allocator, "null");
            continue;
        }
        const lp = logprobs[i - lead];
        try lps.appendSlice(allocator, jsonLogprob(&num, lp.token_logprob));

        try tops.appendSlice(allocator, "{");
        for (lp.top_logprobs, 0..) |t, j| {
            if (j > 0) try tops.appendSlice(allocator, ",");
            scratch.clearRetainingCapacity();
            try tok.decodeAppend(allocator, t.token_id, &scratch);
            try appendLegacyToken(allocator, &tops, scratch.items);
            try tops.appendSlice(allocator, ":");
            try tops.appendSlice(allocator, jsonLogprob(&num, t.logprob));
        }
        try tops.appendSlice(allocator, "}");
    }
    try toks.appendSlice(allocator, "]");
    try lps.appendSlice(allocator, "]");
    try tops.appendSlice(allocator, "]");
    try offs.appendSlice(allocator, "]");
    offset_base.* = offset;

    return try std.fmt.allocPrint(allocator,
        \\{{"tokens":{s},"token_logprobs":{s},"top_logprobs":{s},"text_offset":{s}}}
    , .{ toks.items, lps.items, tops.items, offs.items });
}

/// The half-open token range whose decoded text lands inside `content`.
const ContentTokenRange = struct { start: usize, end: usize };

/// Which of the generated tokens survive into `message.content`.
///
/// OpenAI defines `logprobs.content` as the tokens of the message CONTENT, but
/// the generation also carries the reasoning block, any leaked tool markup and
/// a loop-trimmed tail — all cut before the text reaches the client. Emitting
/// entries for cut text makes the array correspond to nothing the client can
/// see: on every model that thinks, `logprobs.content[0]` was the first token
/// of the reasoning.
///
/// The split helpers return raw slices into `full_text`, so the offset is exact
/// pointer arithmetic. A content that is not a slice of it (a future transform
/// that rewrites rather than cuts) falls back to a search, and failing that to
/// the full range — an array we cannot align is still better than none.
pub fn contentTokenRange(
    allocator: std.mem.Allocator,
    tok: *const Tokenizer,
    token_ids: []const u32,
    full_text: []const u8,
    content: []const u8,
) ContentTokenRange {
    const all = ContentTokenRange{ .start = 0, .end = token_ids.len };
    if (content.len == 0) return .{ .start = 0, .end = 0 };

    const base = @intFromPtr(full_text.ptr);
    const cptr = @intFromPtr(content.ptr);
    const start_off = if (cptr >= base and cptr + content.len <= base + full_text.len)
        cptr - base
    else
        std.mem.indexOf(u8, full_text, content) orelse return all;
    const end_off = start_off + content.len;

    var scratch = std.ArrayList(u8).empty;
    defer scratch.deinit(allocator);
    var start: ?usize = null;
    var off: usize = 0;
    for (token_ids, 0..) |id, i| {
        if (off >= end_off) return .{ .start = start orelse i, .end = i };
        scratch.clearRetainingCapacity();
        tok.decodeAppend(allocator, id, &scratch) catch return all;
        // A token straddling the boundary belongs to content: it put bytes there.
        if (start == null and off + scratch.items.len > start_off) start = i;
        off += scratch.items.len;
    }
    return .{ .start = start orelse token_ids.len, .end = token_ids.len };
}

/// Build the full logprobs object for a non-streaming response.
pub fn formatLogprobsObject(
    allocator: std.mem.Allocator,
    tok: *const Tokenizer,
    token_ids: []const u32,
    logprobs: []const request_mod.LogprobResult,
) ![]const u8 {
    var content_buf = std.ArrayList(u8).empty;
    defer content_buf.deinit(allocator);
    var scratch = std.ArrayList(u8).empty;
    defer scratch.deinit(allocator);

    try content_buf.appendSlice(allocator, "[");
    const count = @min(token_ids.len, logprobs.len);
    for (0..count) |i| {
        if (i > 0) try content_buf.appendSlice(allocator, ",");
        try appendTokenLogprob(allocator, tok, token_ids[i], logprobs[i].token_logprob, logprobs[i].top_logprobs, &content_buf, &scratch);
    }
    try content_buf.appendSlice(allocator, "]");

    return try std.fmt.allocPrint(allocator, "{{\"content\":{s}}}", .{content_buf.items});
}

// ── tests ──

fn tokenLogprobJson(allocator: std.mem.Allocator, tok: *const Tokenizer, id: u32, lp: f32, tops: []const request_mod.TokenLogprob) ![]const u8 {
    var buf = std.ArrayList(u8).empty;
    errdefer buf.deinit(allocator);
    var scratch = std.ArrayList(u8).empty;
    defer scratch.deinit(allocator);
    try appendTokenLogprob(allocator, tok, id, lp, tops, &buf, &scratch);
    return buf.toOwnedSlice(allocator);
}

/// Counts allocator calls without changing their behaviour — lets a test pin
/// how much heap work a formatter does per token.
const CountingAllocator = struct {
    allocs: usize = 0,

    fn allocator(self: *CountingAllocator) std.mem.Allocator {
        return .{
            .ptr = self,
            .vtable = &.{
                .alloc = alloc,
                .resize = std.mem.Allocator.noResize,
                .remap = std.mem.Allocator.noRemap,
                .free = free,
            },
        };
    }

    fn alloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ra: usize) ?[*]u8 {
        const self: *CountingAllocator = @ptrCast(@alignCast(ctx));
        self.allocs += 1;
        return std.testing.allocator.rawAlloc(len, alignment, ra);
    }

    fn free(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ra: usize) void {
        _ = ctx;
        std.testing.allocator.rawFree(memory, alignment, ra);
    }
};

test "stream logprobs: a token whose bytes a stop hold keeps back waits for its chunk" {
    const lens = [_]usize{ 2, 3, 0, 4 };
    try std.testing.expectEqual(@as(usize, 0), sentTokens(&lens, 1));
    try std.testing.expectEqual(@as(usize, 1), sentTokens(&lens, 2));
    try std.testing.expectEqual(@as(usize, 1), sentTokens(&lens, 4));
    try std.testing.expectEqual(@as(usize, 3), sentTokens(&lens, 5));
    try std.testing.expectEqual(@as(usize, 4), sentTokens(&lens, 9));
    try std.testing.expectEqual(@as(usize, 4), sentTokens(&lens, 50));
}

test "formatCompletionsLogprobs: an echoed prompt's first token carries null, the rest shift by one" {
    const allocator = std.testing.allocator;
    var tok = Tokenizer.initEmptyForTests(allocator, .byte_level_bpe);
    defer tok.vocab.deinit();
    defer tok.id_to_token.deinit();
    defer tok.merge_ranks.deinit();
    defer tok.special_tokens.deinit();
    defer tok.unicode_to_byte.deinit();
    try tok.id_to_token.put(1, "The");
    try tok.id_to_token.put(2, " sky");
    try tok.id_to_token.put(3, " is");

    const token_ids = [_]u32{ 1, 2, 3 };
    var t1 = [_]request_mod.TokenLogprob{.{ .token_id = 2, .logprob = -0.5 }};
    var t2 = [_]request_mod.TokenLogprob{.{ .token_id = 3, .logprob = -1.0 }};
    const lps = [_]request_mod.LogprobResult{
        .{ .token_logprob = -0.5, .top_logprobs = &t1 },
        .{ .token_logprob = -1.0, .top_logprobs = &t2 },
    };
    var tbase: usize = 0;
    const json = try formatCompletionsLogprobs(allocator, &tok, &token_ids, &lps, true, &tbase);
    defer allocator.free(json);
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, json, .{});
    defer parsed.deinit();
    const o = parsed.value.object;
    for ([_][]const u8{ "tokens", "token_logprobs", "top_logprobs", "text_offset" }) |k|
        try std.testing.expectEqual(@as(usize, 3), o.get(k).?.array.items.len);
    try std.testing.expect(o.get("token_logprobs").?.array.items[0] == .null);
    try std.testing.expect(o.get("top_logprobs").?.array.items[0] == .null);
    try std.testing.expectApproxEqAbs(@as(f64, -0.5), o.get("token_logprobs").?.array.items[1].float, 1e-6);
    try std.testing.expect(o.get("top_logprobs").?.array.items[2].object.get(" is") != null);
    try std.testing.expectEqual(@as(i64, 7), o.get("text_offset").?.array.items[2].integer);
}

test "formatCompletionsLogprobs: byte fragments of one character keep their own top_logprobs keys (bytes:\\xNN)" {
    const allocator = std.testing.allocator;
    var tok = Tokenizer.initEmptyForTests(allocator, .byte_level_bpe);
    defer tok.vocab.deinit();
    defer tok.id_to_token.deinit();
    defer tok.merge_ranks.deinit();
    defer tok.special_tokens.deinit();
    defer tok.unicode_to_byte.deinit();
    try tok.unicode_to_byte.put(0xE0, 0xE0); // GPT-2's byte map: these two bytes are their own code points
    try tok.unicode_to_byte.put(0xA4, 0xA4);
    try tok.id_to_token.put(1, "à¤"); // the first two bytes of "ए"
    try tok.id_to_token.put(2, "¤");
    try tok.id_to_token.put(3, "à");
    try tok.id_to_token.put(4, "ए");
    var top = [_]request_mod.TokenLogprob{
        .{ .token_id = 1, .logprob = -0.01 },
        .{ .token_id = 4, .logprob = -5.0 },
        .{ .token_id = 2, .logprob = -30.0 },
        .{ .token_id = 3, .logprob = -31.0 },
    };
    const lps = [_]request_mod.LogprobResult{.{ .token_logprob = -0.01, .top_logprobs = &top }};
    var tbase: usize = 0;
    const json = try formatCompletionsLogprobs(allocator, &tok, &[_]u32{1}, &lps, false, &tbase);
    defer allocator.free(json);
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, json, .{});
    defer parsed.deinit();
    const o = parsed.value.object;
    try std.testing.expectEqualStrings("bytes:\\xe0\\xa4", o.get("tokens").?.array.items[0].string);
    const top0 = o.get("top_logprobs").?.array.items[0].object;
    try std.testing.expectEqual(@as(usize, 4), top0.count());
    try std.testing.expectApproxEqAbs(@as(f64, -0.01), top0.get("bytes:\\xe0\\xa4").?.float, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, -5.0), top0.get("ए").?.float, 1e-6);
    try std.testing.expect(top0.get("bytes:\\xa4") != null and top0.get("bytes:\\xe0") != null);
    try std.testing.expectEqual(@as(usize, 2), tbase); // offsets still count the raw bytes
}

test "logprobs: a non-finite value is valid JSON (NaN null, -inf -9999) in both shapes" {
    const allocator = std.testing.allocator;
    var tok = Tokenizer.initEmptyForTests(allocator, .byte_level_bpe);
    defer tok.vocab.deinit();
    defer tok.id_to_token.deinit();
    defer tok.merge_ranks.deinit();
    defer tok.special_tokens.deinit();
    defer tok.unicode_to_byte.deinit();
    try tok.id_to_token.put(1, "a");
    try tok.id_to_token.put(2, "b");
    var top = [_]request_mod.TokenLogprob{ .{ .token_id = 1, .logprob = std.math.nan(f32) }, .{ .token_id = 2, .logprob = -std.math.inf(f32) } };
    const lps = [_]request_mod.LogprobResult{.{ .token_logprob = std.math.nan(f32), .top_logprobs = &top }};
    var tbase: usize = 0;
    const legacy = try formatCompletionsLogprobs(allocator, &tok, &[_]u32{1}, &lps, false, &tbase);
    defer allocator.free(legacy);
    const a = try std.json.parseFromSlice(std.json.Value, allocator, legacy, .{});
    defer a.deinit();
    try std.testing.expect(a.value.object.get("token_logprobs").?.array.items[0] == .null);
    try std.testing.expectEqual(@as(f64, -9999), a.value.object.get("top_logprobs").?.array.items[0].object.get("b").?.float);
    const chat = try tokenLogprobJson(allocator, &tok, 1, std.math.nan(f32), &top);
    defer allocator.free(chat);
    const b = try std.json.parseFromSlice(std.json.Value, allocator, chat, .{});
    defer b.deinit();
    try std.testing.expect(b.value.object.get("logprob").? == .null);
    try std.testing.expectEqual(@as(f64, -9999), b.value.object.get("top_logprobs").?.array.items[1].object.get("logprob").?.float);
}

test "formatCompletionsLogprobs: legacy shape, byte-aligned offsets, escaped tokens" {
    // /v1/completions ignored its `logprobs` field entirely (hardcoded 0) while
    // still emitting the key, so a client read "no alternatives exist" rather
    // than "never asked". Its shape is NOT chat's: four parallel arrays, and
    // `top_logprobs` is a map keyed by token TEXT.
    const allocator = std.testing.allocator;

    var tok = Tokenizer.initEmptyForTests(allocator, .byte_level_bpe);
    defer tok.vocab.deinit();
    defer tok.id_to_token.deinit();
    defer tok.merge_ranks.deinit();
    defer tok.special_tokens.deinit();
    defer tok.unicode_to_byte.deinit();
    // Ids 1..4. Id 4 carries a control byte AND a quote — the escape has to be
    // the shared sink, not a hand-rolled table (the /detokenize class).
    try tok.id_to_token.put(1, "Paris");
    try tok.id_to_token.put(2, ",");
    try tok.id_to_token.put(3, " the");
    try tok.id_to_token.put(4, "a\x01\"b");

    const token_ids = [_]u32{ 1, 2, 3 };
    var t0 = [_]request_mod.TokenLogprob{
        .{ .token_id = 1, .logprob = -0.25 },
        .{ .token_id = 4, .logprob = -3.5 },
    };
    var t1 = [_]request_mod.TokenLogprob{.{ .token_id = 2, .logprob = -0.5 }};
    var t2 = [_]request_mod.TokenLogprob{.{ .token_id = 3, .logprob = -1.0 }};
    const lps = [_]request_mod.LogprobResult{
        .{ .token_logprob = -0.25, .top_logprobs = &t0 },
        .{ .token_logprob = -0.5, .top_logprobs = &t1 },
        .{ .token_logprob = -1.0, .top_logprobs = &t2 },
    };

    var tbase: usize = 0;
    const json = try formatCompletionsLogprobs(allocator, &tok, &token_ids, &lps, false, &tbase);
    defer allocator.free(json);

    // Must be parseable at all — the control byte is the reason that matters.
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, json, .{});
    defer parsed.deinit();
    const o = parsed.value.object;

    // Four arrays, all the same length as the token list.
    for ([_][]const u8{ "tokens", "token_logprobs", "top_logprobs", "text_offset" }) |k| {
        const arr = o.get(k) orelse return error.MissingKey;
        try std.testing.expectEqual(@as(usize, 3), arr.array.items.len);
    }
    try std.testing.expectEqualStrings("Paris", o.get("tokens").?.array.items[0].string);
    // text_offset is the BYTE offset of each token within the completion, which
    // is what a FIM client aligns against — not a token index.
    const offs = o.get("text_offset").?.array.items;
    try std.testing.expectEqual(@as(i64, 0), offs[0].integer); // ""
    try std.testing.expectEqual(@as(i64, 5), offs[1].integer); // "Paris"
    try std.testing.expectEqual(@as(i64, 6), offs[2].integer); // "Paris,"
    // The chosen token's own logprob rides beside the alternatives.
    try std.testing.expectApproxEqAbs(@as(f64, -0.25), o.get("token_logprobs").?.array.items[0].float, 1e-6);
    // top_logprobs is a MAP keyed by token text (OpenAI's shape), and the
    // control-byte token survived the round trip through the escaper.
    const top0 = o.get("top_logprobs").?.array.items[0].object;
    try std.testing.expectEqual(@as(usize, 2), top0.count());
    try std.testing.expect(top0.get("Paris") != null);
    try std.testing.expect(top0.get("a\x01\"b") != null);
}

test "logprobs token strings are valid UTF-8 — a split multi-byte token can't break the body" {
    // A single token is a BPE fragment, so it can carry HALF a multi-byte
    // character; `jsonEscape` passes every byte >= 0x20 through verbatim, so
    // those raw bytes landed in the JSON string and the WHOLE response body
    // stopped being valid UTF-8 — not a degraded field, an unparseable
    // response. Live on Jundot/Qwen3.6-27B-oQ4e-mtp: a `b"\xf0\x9f"` candidate
    // (the first 2 bytes of a 4-byte emoji) in `top_logprobs`.
    //
    // `bytes` already carries the truth, so the string is the lossy view:
    // U+FFFD per invalid sequence, which is what OpenAI's own shape does.
    const allocator = std.testing.allocator;

    var tok = Tokenizer.initEmptyForTests(allocator, .byte_level_bpe);
    defer tok.vocab.deinit();
    defer tok.id_to_token.deinit();
    defer tok.merge_ranks.deinit();
    defer tok.special_tokens.deinit();
    defer tok.unicode_to_byte.deinit();
    // Byte-level BPE stores its vocab in the byte-to-unicode alphabet, so the
    // split sequence has to come out of `decode`, not sit in the vocab: map
    // three placeholder codepoints back onto the raw bytes.
    try tok.unicode_to_byte.put('A', 0xf0);
    try tok.unicode_to_byte.put('B', 0x9f);
    try tok.unicode_to_byte.put('C', 0xe2);
    try tok.unicode_to_byte.put('D', 0x82);
    try tok.id_to_token.put(1, "ok");
    // Leading half of U+1F600, exactly as the live checkpoint emitted it.
    try tok.id_to_token.put(2, "AB");
    // A lone continuation byte, and a 3-byte lead truncated to 2.
    try tok.id_to_token.put(3, "B");
    try tok.id_to_token.put(4, "CD");

    var t0 = [_]request_mod.TokenLogprob{
        .{ .token_id = 1, .logprob = -0.1 },
        .{ .token_id = 2, .logprob = -9.0 },
        .{ .token_id = 3, .logprob = -9.5 },
        .{ .token_id = 4, .logprob = -9.9 },
    };
    const token_ids = [_]u32{1};

    // Chat shape.
    const chat_json = try tokenLogprobJson(allocator, &tok, 2, -9.0, &t0);
    defer allocator.free(chat_json);
    try std.testing.expect(std.unicode.utf8ValidateSlice(chat_json));
    const chat_parsed = try std.json.parseFromSlice(std.json.Value, allocator, chat_json, .{});
    defer chat_parsed.deinit();
    // The lossy string stands in for the split character...
    try std.testing.expectEqualStrings("\u{FFFD}", chat_parsed.value.object.get("token").?.string);
    // ...while `bytes` still reports exactly what the model emitted, so a
    // client that cares can reassemble it across tokens.
    const bytes = chat_parsed.value.object.get("bytes").?.array.items;
    try std.testing.expectEqual(@as(usize, 2), bytes.len);
    try std.testing.expectEqual(@as(i64, 0xf0), bytes[0].integer);
    try std.testing.expectEqual(@as(i64, 0x9f), bytes[1].integer);

    // Legacy /v1/completions shape — same escaper, same guarantee. Its
    // `top_logprobs` is a map keyed by token TEXT, so it carries ONE invalid
    // candidate here: two would both render as U+FFFD and collide into a single
    // key. That collision is OpenAI's own shape reproduced faithfully, not a
    // defect this test should pin away.
    var comp_top = [_]request_mod.TokenLogprob{
        .{ .token_id = 1, .logprob = -0.1 },
        .{ .token_id = 2, .logprob = -9.0 },
    };
    const comp_lps = [_]request_mod.LogprobResult{.{ .token_logprob = -0.1, .top_logprobs = &comp_top }};
    var tbase: usize = 0;
    const comp_json = try formatCompletionsLogprobs(allocator, &tok, &token_ids, &comp_lps, false, &tbase);
    defer allocator.free(comp_json);
    try std.testing.expect(std.unicode.utf8ValidateSlice(comp_json));
    const comp_parsed = try std.json.parseFromSlice(std.json.Value, allocator, comp_json, .{});
    defer comp_parsed.deinit();
    // text_offset stays on the RAW byte length — it indexes the completion the
    // client received, which is unaffected by how the string renders.
    try std.testing.expectEqual(@as(usize, 2), tbase);

    // Valid UTF-8 is untouched, including multi-byte that arrives whole.
    try tok.id_to_token.put(5, "é€");
    const clean = try tokenLogprobJson(allocator, &tok, 5, -1.0, &[_]request_mod.TokenLogprob{});
    defer allocator.free(clean);
    const clean_parsed = try std.json.parseFromSlice(std.json.Value, allocator, clean, .{});
    defer clean_parsed.deinit();
    try std.testing.expectEqualStrings("é€", clean_parsed.value.object.get("token").?.string);
}

test "contentTokenRange: logprobs cover the CONTENT, not the reasoning we stripped" {
    // `logprobs.content` is defined as the tokens of the message content, but we
    // built it from the whole generation — so on every model that thinks, entry
    // 0 was the first token of the *reasoning* and the array lined up with
    // nothing the client could see. Measured on Qwen3.6-27B (3 builds),
    // Qwen3.6-35B-A3B, gemma-4-31b, gemma-4-e4b, Qwen3-4B and LFM2.5.
    const allocator = std.testing.allocator;

    var tok = Tokenizer.initEmptyForTests(allocator, .byte_level_bpe);
    defer tok.vocab.deinit();
    defer tok.id_to_token.deinit();
    defer tok.merge_ranks.deinit();
    defer tok.special_tokens.deinit();
    defer tok.unicode_to_byte.deinit();
    try tok.id_to_token.put(1, "<think>");
    try tok.id_to_token.put(2, "\nBecause.\n");
    try tok.id_to_token.put(3, "</think>");
    try tok.id_to_token.put(4, "Can");
    try tok.id_to_token.put(5, "berra");

    const token_ids = [_]u32{ 1, 2, 3, 4, 5 };
    const full = "<think>\nBecause.\n</think>Canberra";
    const content = full[("<think>\nBecause.\n</think>").len..];
    try std.testing.expectEqualStrings("Canberra", content);

    const r = contentTokenRange(allocator, &tok, &token_ids, full, content);
    try std.testing.expectEqual(@as(usize, 3), r.start);
    try std.testing.expectEqual(@as(usize, 5), r.end);

    // Whole text as content (a model that did not think) keeps every entry.
    const all = contentTokenRange(allocator, &tok, &token_ids, full, full);
    try std.testing.expectEqual(@as(usize, 0), all.start);
    try std.testing.expectEqual(@as(usize, 5), all.end);

    // Empty content (a turn that was all reasoning) emits no entries rather
    // than the reasoning's.
    const none = contentTokenRange(allocator, &tok, &token_ids, full, full[0..0]);
    try std.testing.expectEqual(@as(usize, 0), none.start);
    try std.testing.expectEqual(@as(usize, 0), none.end);

    // A content slice we cannot locate keeps the full range: an array we can't
    // align is still better than dropping it silently.
    const foreign = contentTokenRange(allocator, &tok, &token_ids, full, "not in there");
    try std.testing.expectEqual(@as(usize, 0), foreign.start);
    try std.testing.expectEqual(@as(usize, 5), foreign.end);

    // A token straddling the boundary belongs to content — it put bytes there.
    const mid = contentTokenRange(allocator, &tok, &token_ids, full, full[("<think>\nBecause.\n</thi").len..]);
    try std.testing.expectEqual(@as(usize, 2), mid.start);
}

test "logprobs formatters do no per-token or per-byte heap work" {
    // Rendering allocated once per decoded byte AND per token AND per
    // alternative — a 64-token reply at top_logprobs=8 paid ~2000 allocator
    // calls. Everything now appends into buffers that amortize, so the count
    // is bound by buffer growth, not by token count.
    var counting = CountingAllocator{};
    const allocator = counting.allocator();

    var tok = Tokenizer.initEmptyForTests(std.testing.allocator, .byte_level_bpe);
    defer tok.vocab.deinit();
    defer tok.id_to_token.deinit();
    defer tok.merge_ranks.deinit();
    defer tok.special_tokens.deinit();
    defer tok.unicode_to_byte.deinit();
    var words: [16][]const u8 = undefined;
    for (&words, 0..) |*w, id| w.* = try std.fmt.allocPrint(std.testing.allocator, "w{d}", .{id});
    defer for (words) |w| std.testing.allocator.free(w);
    for (words, 0..) |w, id| try tok.id_to_token.put(@intCast(id), w);

    var ids: [64]u32 = undefined;
    var top: [8]request_mod.TokenLogprob = undefined;
    for (&top, 0..) |*t, j| t.* = .{ .token_id = @intCast(j + 1), .logprob = -@as(f32, @floatFromInt(j)) };
    var lps: [64]request_mod.LogprobResult = undefined;
    for (&ids, &lps, 0..) |*id, *lp, i| {
        id.* = @intCast(i % 16);
        lp.* = .{ .token_logprob = -0.5, .top_logprobs = &top };
    }

    counting.allocs = 0;
    const chat = try formatLogprobsObject(allocator, &tok, &ids, &lps);
    defer allocator.free(chat);
    try std.testing.expect(counting.allocs <= 30);

    counting.allocs = 0;
    var tbase: usize = 0;
    const legacy = try formatCompletionsLogprobs(allocator, &tok, &ids, &lps, false, &tbase);
    defer allocator.free(legacy);
    try std.testing.expect(counting.allocs <= 30);

    // `note` pays one scratch decode per token and nothing else.
    counting.allocs = 0;
    var sl = StreamLogprobs{ .allocator = allocator, .tok = &tok, .stream = null, .enabled = true };
    defer sl.deinit();
    for (ids) |id| try sl.note(id);
    try std.testing.expect(counting.allocs <= 16);
    try std.testing.expectEqual(@as(usize, 64), sl.ids.items.len);
    for (sl.lens.items, ids) |len, id| try std.testing.expectEqual(words[id].len, len);
}
