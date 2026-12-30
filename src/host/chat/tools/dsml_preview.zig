//! Provisional string fields from the committed DSML stream.

const std = @import("std");
const declaresString = @import("schema.zig").declaresString;

pub const Event = struct {
    index: usize,
    name: []const u8,
    parameter: []const u8,
    text: ?[]const u8 = null,
};

const Span = struct {
    start: usize,
    end: usize,

    fn slice(self: Span, buf: []const u8) []const u8 {
        return buf[self.start..self.end];
    }
};

/// Only canonical DSML is previewable. Leave recovery and all decisions about
/// execution to the final parser. Offsets survive growth of the gate's buffer.
pub const Preview = struct {
    pos: usize = 0,
    scan: usize = 0,
    state: enum { preamble, invocation, parameter, value, done } = .preamble,
    index: usize = 0,
    name: Span = undefined,
    key: ?Span = null,

    pub fn next(self: *Preview, buf: []const u8, tools: std.json.Value, parallel: bool) ?Event {
        while (self.pos < buf.len) {
            switch (self.state) {
                .done => return null,
                .value => {
                    const start = self.pos;
                    const end = self.valueEnd(buf);
                    if (self.key) |key| {
                        if (end > start) return .{ .index = self.index, .name = self.name.slice(buf), .parameter = key.slice(buf), .text = buf[start..end] };
                    }
                    if (self.state == .value) return null;
                    continue;
                },
                // Never skip a possible [THINK] or <think> opener to reach a call.
                .preamble => self.pos = std.mem.indexOfAnyPos(u8, buf, self.pos, "<[") orelse buf.len,
                else => while (self.pos < buf.len and std.ascii.isWhitespace(buf[self.pos])) {
                    self.pos += 1;
                },
            }
            if (self.pos == buf.len) return null;
            const end = std.mem.indexOfScalarPos(u8, buf, @max(self.scan, self.pos), '>') orelse {
                self.scan = buf.len;
                return null;
            };
            const raw = buf[self.pos..end];
            self.pos = end + 1;
            if (std.mem.eql(u8, raw, "</｜DSML｜invoke") or std.mem.eql(u8, raw, "</｜DSML｜ invoke")) {
                if (self.state != .parameter or !parallel) return self.stop();
                self.index += 1;
                self.state = .invocation;
                continue;
            }
            const marker = "<｜DSML｜";
            if (raw.len <= marker.len or !std.mem.startsWith(u8, raw, marker)) return self.stop();
            const tag = raw[marker.len + @as(usize, @intFromBool(raw[marker.len] == ' ')) ..];
            if (self.state == .preamble and (std.mem.eql(u8, tag, "calls") or std.mem.eql(u8, tag, "tool_calls"))) {
                self.state = .invocation;
                continue;
            }
            const prefix: []const u8 = if (self.state == .parameter) "parameter name=\"" else "invoke name=\"";
            if (!std.mem.startsWith(u8, tag, prefix)) return self.stop();
            const rest = tag[prefix.len..];
            const n = std.mem.indexOfScalar(u8, rest, '"') orelse return self.stop();
            if (n == 0 or std.mem.indexOfAny(u8, rest[0..n], "<\r\n") != null) return self.stop();
            const span: Span = .{ .start = end - rest.len, .end = end - rest.len + n };
            const tail = rest[n + 1 ..];
            if (self.state != .parameter) {
                if (tail.len != 0) return self.stop();
                self.name = span;
                self.state = .parameter;
                continue;
            }
            self.state = .value;
            self.key = null;
            if (std.mem.eql(u8, tail, " string=\"false\"")) continue;
            if (!std.mem.eql(u8, tail, " string=\"true\"")) return self.stop();
            const name = self.name.slice(buf);
            if (declaresString(tools, name, span.slice(buf))) {
                self.key = span;
                return .{ .index = self.index, .name = name, .parameter = span.slice(buf) };
            }
        }
        return null;
    }

    fn stop(self: *Preview) ?Event {
        self.state = .done;
        return null;
    }

    fn valueEnd(self: *Preview, buf: []const u8) usize {
        while (self.pos < buf.len) {
            const tail = buf[self.pos..];
            if (tail[0] == '<') {
                inline for (.{ "</｜DSML｜parameter>", "</｜DSML｜ parameter>" }) |marker| {
                    if (tail.len < marker.len and std.mem.startsWith(u8, marker, tail)) return self.pos;
                    if (std.mem.startsWith(u8, tail, marker)) {
                        const end = self.pos;
                        self.pos += marker.len;
                        self.state = .parameter;
                        return end;
                    }
                }
            }
            if (tail[0] < 0x80) {
                self.pos += 1;
                continue;
            }
            const seq = @import("../../../sdk/util/json_text.zig").utf8Next(buf, self.pos);
            if (!seq.valid and seq.end == buf.len and tail.len < (std.unicode.utf8ByteSequenceLength(tail[0]) catch 1)) break;
            self.pos = seq.end;
        }
        return self.pos;
    }
};

const t = std.testing;
const fixture =
    \\[{"type":"function","function":{"name":"write_note","parameters":{"type":"object","properties":{"text":{"type":"string"},"n":{"type":"integer"}}}}}]
;
const opener = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"write_note\">\n";
const field = "<｜DSML｜ parameter name=\"text\" string=\"true\">";
const close = "</｜DSML｜ parameter>";
const ending = "</｜DSML｜ invoke></｜DSML｜ calls>";

test "DSML preview: readable before close, every byte split, canonical last duplicate wins" {
    const doc = try std.json.parseFromSlice(std.json.Value, t.allocator, fixture, .{});
    defer doc.deinit();
    const value = "Hello 雪\n\"\\<tag> 1 < 2 </｜DSML｜ parameterX>";
    const prefix = opener ++ field ++ value;
    const full = prefix ++ close ++ field ++ "corrected" ++ close ++ ending;
    var p: Preview = .{};
    var seen: std.ArrayList(u8) = .empty;
    defer seen.deinit(t.allocator);
    var starts: usize = 0;
    for (1..full.len + 1) |end| {
        while (p.next(full[0..end], doc.value, true)) |ev| {
            try t.expectEqualStrings("text", ev.parameter);
            if (ev.text) |text| {
                try t.expect(std.unicode.utf8ValidateSlice(text));
                try seen.appendSlice(t.allocator, text);
            } else {
                starts += 1;
                seen.clearRetainingCapacity();
            }
        }
        if (end == prefix.len) try t.expectEqualStrings(value, seen.items);
    }
    try t.expectEqual(2, starts);
    try t.expectEqualStrings("corrected", seen.items);
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const calls = (try @import("parse.zig").parseToolCalls(arena.allocator(), full)).?;
    try t.expectEqualStrings("{\"text\":\"corrected\"}", calls[0].arguments);
    const cut = (try @import("parse.zig").parseToolCalls(arena.allocator(), prefix)).?;
    try t.expectEqualStrings("{}", cut[0].arguments);
}

test "DSML preview: a broken UTF-8 sequence cannot swallow the next delimiter" {
    const doc = try std.json.parseFromSlice(std.json.Value, t.allocator, fixture, .{});
    defer doc.deinit();
    const raw = opener ++ field ++ "note\xc2" ++ close ++ "<｜DSML｜ parameter name=\"n\" string=\"false\">42" ++ close ++ ending;
    var p: Preview = .{};
    try t.expect(p.next(raw, doc.value, true).?.text == null);
    try t.expectEqualStrings("note\xc2", p.next(raw, doc.value, true).?.text.?);
    try t.expect(p.next(raw, doc.value, true) == null);
}

test "DSML preview: schema, malformed tags, empty strings and parallel clamp" {
    const doc = try std.json.parseFromSlice(std.json.Value, t.allocator, fixture, .{});
    defer doc.deinit();
    for ([_][]const u8{
        "<think>" ++ opener ++ field ++ "hidden",
        "<｜DSML｜invoke name=\"other\">" ++ field ++ "hidden",
        opener ++ "<｜DSML｜parameter name=\"n\" string=\"true\">3",
        opener ++ "<｜DSML｜parameter name=\"text\" string=\"false\">3",
        opener ++ "<｜DSML｜parameter name=\"text\" string=\"true>hidden",
        "<tool_call>" ++ opener ++ field ++ "hidden",
    }) |raw| {
        var p: Preview = .{};
        try t.expect(p.next(raw, doc.value, true) == null);
    }
    const raw = "<｜DSML｜tool_calls><｜DSML｜invoke name=\"write_note\"><｜DSML｜parameter name=\"n\" string=\"false\">1</｜DSML｜parameter>" ++ field ++ close ++ "</｜DSML｜invoke><｜DSML｜invoke name=\"write_note\">" ++ field ++ "next" ++ close ++ ending;
    for ([_]bool{ true, false }) |parallel| {
        var p: Preview = .{};
        try t.expect(p.next(raw, doc.value, parallel).?.text == null);
        if (parallel) {
            try t.expectEqual(1, p.next(raw, doc.value, parallel).?.index);
            try t.expectEqualStrings("next", p.next(raw, doc.value, parallel).?.text.?);
        }
        try t.expect(p.next(raw, doc.value, parallel) == null);
    }
}
