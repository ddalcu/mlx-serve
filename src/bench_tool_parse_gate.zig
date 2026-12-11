// bench_tool_parse_gate.zig — measures PRBot item 3 on the changed code:
// the token loop's partial reparse of the tool buffer, OLD (per delimiter
// token, the merged-PR behavior) vs NEW (opener gate + 256-byte spacing,
// this branch). CPU-only, no GPU, no model.
//
//   zig run src/bench_tool_parse_gate.zig
//
// It drives the REAL parseToolCallsForRequest over a synthetic prose
// lead-in followed by a hermes-shaped tool call, tokenized the way the
// stream loop sees tokens (delimiter-bearing vs not, same split the
// real loop keys on), and reports wall seconds and parse counts.

const std = @import("std");
const pipeline = @import("host/chat/tools/pipeline.zig");

fn nameDelimiterToken(token: []const u8) bool {
    return std.mem.indexOfAny(u8, token, "\"'>}=,: \t\n\r") != null;
}

fn toolHeaderOpenerCandidate(token: []const u8) bool {
    return std.mem.indexOfAny(u8, token, "<{") != null;
}

fn toolHeaderParseDue(has_opener: bool, buf_len: usize, next_parse_len: usize) bool {
    return has_opener and buf_len >= next_parse_len;
}

fn tokenizeWords(alloc: std.mem.Allocator, words: []const []const u8) ![][]const u8 {
    var toks: std.ArrayList([]const u8) = .empty;
    for (words) |w| {
        // The real loop keys on delimiter-bearing tokens; give most words a
        // trailing space so they read as delimiters (that is the item-3
        // complaint: most tokens fire the parse).
        try toks.append(alloc, try std.fmt.allocPrint(alloc, "{s} ", .{w}));
    }
    return toks.toOwnedSlice(alloc);
}

const Params = struct {
    words: usize,
    gated: bool,
};

fn runLoop(alloc: std.mem.Allocator, p: Params, clock: *Clock) !struct { ns: u64, parses: usize } {
    var prng = std.Random.DefaultPrng.init(0x5eed);
    const rand = prng.random();

    // Prose lead-in: words without `<` or `{`.
    var word_list: std.ArrayList([]const u8) = .empty;
    const vocab = [_][]const u8{ "the", "of", "and", "bridge", "engineers", "century", "steel", "river", "design", "spans" };
    var i: usize = 0;
    while (i < p.words) : (i += 1) {
        try word_list.append(alloc, vocab[rand.intRangeLessThan(usize, 0, vocab.len)]);
    }
    // The call, hermes-shaped, arrives after the prose.
    try word_list.append(alloc, "<tool_call>");
    try word_list.append(alloc, "{\"name\"");
    try word_list.append(alloc, ":\"write_file\"");
    try word_list.append(alloc, ",\"arguments\"");
    try word_list.append(alloc, ":{\"path\":\"/tmp/x\"}}");
    const tokens = try tokenizeWords(alloc, word_list.items);

    var text_buf: std.ArrayList(u8) = .empty;
    defer text_buf.deinit(alloc);
    var parses: usize = 0;
    var next_parse_len: usize = 0;
    var has_opener = false;

    for (tokens) |tok| {
        try text_buf.appendSlice(alloc, tok);
        if (!nameDelimiterToken(tok)) continue;
        if (p.gated) {
            if (!has_opener and toolHeaderOpenerCandidate(tok)) has_opener = true;
            if (!toolHeaderParseDue(has_opener, text_buf.items.len, next_parse_len)) continue;
            next_parse_len = text_buf.items.len + 256;
        }
        parses += 1;
        const calls = try pipeline.parseToolCallsForRequest(alloc, text_buf.items, null, true);
        if (calls) |cs| {
            for (cs) |tc| {
                alloc.free(tc.name);
                alloc.free(tc.arguments);
            }
            alloc.free(cs);
        }
    }
    const ns = clock.lap();
    return .{ .ns = ns, .parses = parses };
}

const Clock = struct {
    io: std.Io,
    mark: std.Io.Timestamp,
    fn init() Clock {
        const io = std.Io.Threaded.global_single_threaded.io();
        return .{ .io = io, .mark = std.Io.Timestamp.now(io, .boot) };
    }
    fn lap(self: *Clock) u64 {
        const now = std.Io.Timestamp.now(self.io, .boot);
        const d: u64 = @intCast(self.mark.untilNow(self.io, .boot).nanoseconds);
        self.mark = now;
        return d;
    }
};

pub fn main() !void {
    var clock = Clock.init();
    var stdout_buf: [4096]u8 = undefined;
    var stdout_w = std.Io.File.stdout().writerStreaming(clock.io, &stdout_buf);
    const stdout = &stdout_w.interface;
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    const alloc = arena.allocator();

    inline for (.{ 500, 2000, 6000 }) |words| {
        const old = try runLoop(alloc, .{ .words = words, .gated = false }, &clock);
        const new = try runLoop(alloc, .{ .words = words, .gated = true }, &clock);
        try stdout.print(
            "words={d}  OLD {d}.ms/parses={d}   NEW {d}.ms/parses={d}   ratio={d:.1}x\n",
            .{ words, old.ns / 1_000_000, old.parses, new.ns / 1_000_000, new.parses, @as(f64, @floatFromInt(old.ns)) / @as(f64, @floatFromInt(new.ns)) },
        );
    }
    try stdout.flush();
}
