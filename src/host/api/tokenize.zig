//! decodeTokens; tokenize/detokenize

const std = @import("std");
const tokenizer_mod = @import("../../sdk/tokenizer/tokenizer.zig");
const chat_mod = @import("../chat/chat.zig");
const log = @import("../../sdk/util/log.zig");
const json_text = @import("../../sdk/util/json_text.zig");
const model_registry_mod = @import("../registry/registry.zig");
const Tokenizer = tokenizer_mod.Tokenizer;
const LoadedModel = model_registry_mod.LoadedModel;
const testing = std.testing;

const Conn = @import("../http/conn.zig").Conn;
const tokenVocabSize = @import("completions.zig").tokenVocabSize;
const parseTokenIds = @import("completions.zig").parseTokenIds;
const sendResponse = @import("../http/respond.zig").sendResponse;
const sendErrorResponse = @import("../http/errors.zig").sendErrorResponse;
const jsonEscape = @import("format.zig").jsonEscape;
const utf8TrailingIncomplete = @import("format.zig").utf8TrailingIncomplete;

/// Decode a slice of token IDs to bytes through the model's own vocabulary: a GGUF engine's, else the loaded
/// tokenizer. Used by the request handlers' streaming + final-decode paths.
pub fn decodeTokens(
    allocator: std.mem.Allocator,
    lm: *LoadedModel,
    tok: *const Tokenizer,
    ids: []const u32,
    strip_leading_space: bool,
) ![]u8 {
    if (lm.engine) |e| if (e.caps().owns_tokenizer) return e.decode(allocator, ids);
    return tok.decode(allocator, ids, strip_leading_space);
}

/// Append a single decoded token's bytes into caller-owned `out` (reusing its capacity).
pub fn decodeTokenAppend(
    allocator: std.mem.Allocator,
    lm: *LoadedModel,
    tok: *const Tokenizer,
    id: u32,
    out: *std.ArrayList(u8),
) !void {
    if (lm.engine) |e| if (e.caps().owns_tokenizer) return e.decodeAppend(allocator, id, out);
    return tok.decodeAppend(allocator, id, out);
}

/// Decode a single token into `out`, carrying incomplete trailing UTF-8 codepoints across tokens.
pub const Utf8Carry = struct {
    buf: [3]u8 = undefined,
    len: u8 = 0,
    /// Drop ONE leading ' ' from the first text a SentencePiece stream emits —
    /// the strip `decodeSentencePiece` applies to a buffered decode — so stream
    /// and non-stream start on the same byte. Off under a proto constraint,
    /// where the buffered decode keeps the space too.
    strip_lead_space: bool = false,

    pub const Decoded = struct {
        text: []const u8,
        raw_token_len: usize,
        dropped_carry: usize,
    };

    pub fn decodeAppend(
        self: *Utf8Carry,
        allocator: std.mem.Allocator,
        lm: *LoadedModel,
        tok: *const Tokenizer,
        token_id: u32,
        drop_carry: bool,
        out: *std.ArrayList(u8),
    ) !Decoded {
        out.clearRetainingCapacity();
        var dropped: usize = 0;
        if (self.len > 0) {
            if (drop_carry) {
                dropped = self.len;
            } else {
                try out.appendSlice(allocator, self.buf[0..self.len]);
            }
            self.len = 0;
        }
        const raw_start = out.items.len;
        try decodeTokenAppend(allocator, lm, tok, token_id, out);
        const raw_len = out.items.len - raw_start;
        const tail = utf8TrailingIncomplete(out.items);
        if (tail > 0) {
            @memcpy(self.buf[0..tail], out.items[out.items.len - tail ..]);
            self.len = @intCast(tail);
            out.shrinkRetainingCapacity(out.items.len - tail);
        }
        var text = out.items;
        if (self.strip_lead_space and text.len > 0) {
            self.strip_lead_space = false;
            const via_tok = lm.engine == null or !lm.engine.?.caps().owns_tokenizer;
            if (via_tok and tok.tok_type == .sentencepiece_bpe and text[0] == ' ') text = text[1..];
        }
        return .{ .text = text, .raw_token_len = raw_len, .dropped_carry = dropped };
    }
};

/// Text -> ids through the model's own vocabulary: an embedded engine's GGUF
/// vocab, else the loaded BPE tokenizer (an engine model's `tok` is an empty stub).
/// `add_special` reaches llama.cpp only.
pub fn encodeText(allocator: std.mem.Allocator, lm: *const LoadedModel, tok: *const Tokenizer, text: []const u8, add_special: bool) ![]u32 {
    if (lm.engine) |e| if (e.caps().owns_tokenizer) return e.tokenize(allocator, text, add_special);
    return tok.encode(allocator, text);
}

/// `encodeText`'s length for a usage count, which never fails a reply: 0 when the text does not encode.
pub fn countTextTokens(allocator: std.mem.Allocator, lm: *const LoadedModel, tok: *const Tokenizer, text: []const u8) u32 {
    const ids = encodeText(allocator, lm, tok, text, false) catch return 0;
    defer allocator.free(ids);
    return @intCast(ids.len);
}

pub fn handleTokenize(
    allocator: std.mem.Allocator,
    stream: *Conn,
    body: []const u8,
    lm: *LoadedModel,
) !void {
    const tok = lm.tokenizer.?;
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, body, .{}) catch {
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Invalid JSON", 400);
        return;
    };
    defer parsed.deinit();
    if (parsed.value != .object) {
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Request body must be a JSON object", 400);
        return;
    }
    const root = parsed.value.object;

    const content = if (root.get("content")) |v| (if (v == .string) v.string else null) else null;
    if (content == null) {
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "'content' is required", 400);
        return;
    }

    const ids = try encodeText(allocator, lm, tok, content.?, true);
    defer allocator.free(ids);

    var result = std.ArrayList(u8).empty;
    defer result.deinit(allocator);
    try result.appendSlice(allocator, "{\"tokens\":[");
    for (ids, 0..) |id, i| {
        if (i > 0) try result.append(allocator, ',');
        var num_buf: [12]u8 = undefined;
        const num = std.fmt.bufPrint(&num_buf, "{d}", .{id}) catch continue;
        try result.appendSlice(allocator, num);
    }
    try result.appendSlice(allocator, "]}");

    log.debug("POST /tokenize -> {d} tokens\n", .{ids.len});
    try sendResponse(stream, "200 OK", "application/json", result.items);
}

pub fn handleDetokenize(
    allocator: std.mem.Allocator,
    stream: *Conn,
    body: []const u8,
    lm: *LoadedModel,
) !void {
    const tok = lm.tokenizer.?;
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, body, .{}) catch {
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Invalid JSON", 400);
        return;
    };
    defer parsed.deinit();
    if (parsed.value != .object) {
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Request body must be a JSON object", 400);
        return;
    }
    const root = parsed.value.object;

    const tokens_val = root.get("tokens") orelse {
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "'tokens' is required", 400);
        return;
    };
    if (tokens_val != .array) {
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "'tokens' must be an array", 400);
        return;
    }

    const ids = try allocator.alloc(u32, tokens_val.array.items.len);
    defer allocator.free(ids);
    if (!parseTokenIds(tokens_val.array.items, tokenVocabSize(lm), ids)) {
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "'tokens' must be integers inside the model's vocabulary", 400);
        return;
    }

    const text = try decodeTokens(allocator, lm, tok, ids, false);
    defer allocator.free(text);

    const result = try detokenizeResponseJson(allocator, text);
    defer allocator.free(result);

    log.debug("POST /detokenize -> {d} tokens -> {d} chars\n", .{ ids.len, text.len });
    try sendResponse(stream, "200 OK", "application/json", result);
}

/// `{"content": <text>}` with the text escaped by the SHARED escaper.
///
/// This handler used to hand-roll a five-character escape table and pass every
/// other byte through raw, so any token whose bytes are below 0x20 produced a
/// body no JSON parser accepts — found live detokenizing single ids
/// while cross-checking a vocabulary. Same class as the control-byte rule on
/// the chat render path: a decoded token is arbitrary bytes, so it goes through
/// `appendJsonString`, never a local switch.
fn detokenizeResponseJson(allocator: std.mem.Allocator, text: []const u8) ![]u8 {
    var result = std.ArrayList(u8).empty;
    errdefer result.deinit(allocator);
    try result.appendSlice(allocator, "{\"content\":");
    try chat_mod.appendJsonString(allocator, &result, text);
    try result.append(allocator, '}');
    return result.toOwnedSlice(allocator);
}

/// OpenAI `n` (choice count): this is a single-choice engine and n>1 is
/// deliberately unimplemented (YAGNI — no agent client sends it). Silently
/// returning one choice for n=2 is the silent-no-op class llmprobe flags;
/// reject with an honest 400 instead. Absent, null, 1, or 1.0 all mean
/// "one choice" and pass.
/// jsonEscape with an OOM fallback to the literal `""`. Ownership is reported
/// by PROVENANCE (`owned`), never inferred from content — escaping an empty
/// string also yields `""` but that one is allocated (2-byte leak per
/// all-reasoning request under the old content-equality defer).
const EscapedText = struct { slice: []const u8, owned: bool };

pub fn jsonEscapeOrEmpty(allocator: std.mem.Allocator, text: []const u8) EscapedText {
    const s = jsonEscape(allocator, text) catch return .{ .slice = "\"\"", .owned = false };
    return .{ .slice = s, .owned = true };
}

// ── tests ──

test "jsonEscapeOrEmpty: escaping an empty string is OWNED (leak class 2026-07-19)" {
    // The old inline pattern decided ownership by CONTENT
    // (`if (!mem.eql(escaped, "\"\"")) free`), so a legitimately-allocated
    // escape of "" — every all-reasoning generation with empty visible
    // content — matched the OOM-fallback literal and leaked 2 bytes per
    // request. Ownership keys on provenance; std.testing.allocator fails
    // this test on any leak.
    const a = std.testing.allocator;
    const empty = jsonEscapeOrEmpty(a, "");
    try std.testing.expect(empty.owned);
    try std.testing.expectEqualStrings("\"\"", empty.slice);
    if (empty.owned) a.free(empty.slice);

    const text = jsonEscapeOrEmpty(a, "hi \"there\"");
    try std.testing.expect(text.owned);
    try std.testing.expectEqualStrings("\"hi \\\"there\\\"\"", text.slice);
    if (text.owned) a.free(text.slice);
}

test "detokenizeResponseJson escapes arbitrary token bytes (control-byte class)" {
    const allocator = testing.allocator;
    // A decoded token is arbitrary bytes. The old hand-rolled escaper covered
    // five characters and passed everything else through, so a single id whose
    // bytes are below 0x20 shipped a body no JSON parser accepts — live
    // while cross-checking a vocabulary id by id.
    const nasty = "a\x01b\x1fc\"d\\e\nf\tg";
    const out = try detokenizeResponseJson(allocator, nasty);
    defer allocator.free(out);
    for (out) |c| try testing.expect(c >= 0x20);

    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, out, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings(nasty, parsed.value.object.get("content").?.string);

    // Ordinary text is untouched apart from the quoting.
    const plain = try detokenizeResponseJson(allocator, "hello");
    defer allocator.free(plain);
    try testing.expectEqualStrings("{\"content\":\"hello\"}", plain);
}

test "Utf8Carry joins byte-fallback tokens into the character the buffered decode writes" {
    const a = testing.allocator;
    var tok = Tokenizer.initEmptyForTests(a, .sentencepiece_bpe);
    defer tok.deinit();
    tok.byte_fallback_decode = true;
    for ([_][]const u8{ "<0xF0>", "<0x9F>", "<0x98>", "<0x80>", "\xe2\x96\x81ok", "<0xC3>" }, 0..) |token, id| {
        try tok.id_to_token.put(@intCast(id), token);
    }
    var lm: LoadedModel = undefined;
    lm.engine = null;

    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);
    var got: std.ArrayList(u8) = .empty;
    defer got.deinit(a);
    // A whole character split over four tokens, then a run that never completes.
    for ([_][]const u32{ &.{ 0, 1, 2, 3, 4 }, &.{ 5, 4 } }) |ids| {
        got.clearRetainingCapacity();
        var carry: Utf8Carry = .{};
        for (ids) |id| {
            const dec = try carry.decodeAppend(a, &lm, &tok, id, false, &buf);
            try got.appendSlice(a, dec.text);
        }
        const want = try tok.decode(a, ids, false);
        defer a.free(want);
        // What the client reads: the JSON escaper replaces invalid bytes.
        const sent = try json_text.utf8Sanitize(a, got.items);
        defer a.free(sent);
        try testing.expectEqualStrings(want, sent);
    }
}

test "Utf8Carry ships the SentencePiece lead space like the buffered decode" {
    const a = testing.allocator;
    var tok = Tokenizer.initEmptyForTests(a, .sentencepiece_bpe);
    defer tok.deinit();
    try tok.id_to_token.put(1, "\xe2\x96\x81Hello");
    try tok.id_to_token.put(2, "\xe2\x96\x81world");
    var lm: LoadedModel = undefined;
    lm.engine = null;

    const ids = [_]u32{ 1, 2 };
    const want = try tok.decode(a, &ids, true); // "Hello world"
    defer a.free(want);

    var carry: Utf8Carry = .{ .strip_lead_space = true };
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);
    var got: std.ArrayList(u8) = .empty;
    defer got.deinit(a);
    for (ids) |id| {
        const dec = try carry.decodeAppend(a, &lm, &tok, id, false, &buf);
        try got.appendSlice(a, dec.text);
    }
    try testing.expectEqualStrings(want, got.items);

    // An empty first decode (an unknown or silent id) does not spend the strip.
    var carry2: Utf8Carry = .{ .strip_lead_space = true };
    const silent = try carry2.decodeAppend(a, &lm, &tok, 999, false, &buf);
    try testing.expectEqual(@as(usize, 0), silent.text.len);
    const first = try carry2.decodeAppend(a, &lm, &tok, 1, false, &buf);
    try testing.expectEqualStrings("Hello", first.text);

    // The proto-constraint arm ships the raw piece, like the buffered decode.
    var keep: Utf8Carry = .{};
    _ = try keep.decodeAppend(a, &lm, &tok, 1, false, &buf);
    const second = try keep.decodeAppend(a, &lm, &tok, 2, false, &buf);
    try testing.expectEqualStrings(" world", second.text);
}
