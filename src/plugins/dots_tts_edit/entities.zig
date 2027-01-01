//! HTML5 character references in text and substitution values. A replacement is never decoded again.
const std = @import("std");
const Text = []const u8;
const Bytes = std.ArrayList(u8);
const Allocator = std.mem.Allocator;

fn scalar(a: Allocator, out: *Bytes, cp: u21) !void {
    var buf: [4]u8 = undefined;
    const n = try std.unicode.utf8Encode(cp, &buf);
    try out.appendSlice(a, buf[0..n]);
}

fn numeric(a: Allocator, out: *Bytes, text: Text) !usize {
    const hex = text.len > 1 and (text[1] == 'x' or text[1] == 'X');
    const first: usize = if (hex) 2 else 1;
    var end = first;
    while (end < text.len and (if (hex) std.ascii.isHex(text[end]) else std.ascii.isDigit(text[end]))) end += 1;
    if (end == first) return 0;
    const cp = std.fmt.parseInt(u21, text[first..end], if (hex) 16 else 10) catch 0xfffd;
    const c1 = [_]u21{
        0x20ac, 0x81, 0x201a, 0x192, 0x201e, 0x2026, 0x2020, 0x2021,
        0x2c6, 0x2030, 0x160, 0x2039, 0x152, 0x8d, 0x17d, 0x8f,
        0x90, 0x2018, 0x2019, 0x201c, 0x201d, 0x2022, 0x2013, 0x2014,
        0x2dc, 0x2122, 0x161, 0x203a, 0x153, 0x9d, 0x17e, 0x178,
    };
    switch (cp) {
        0, 0xd800...0xdfff, 0x110000...0x1fffff => try scalar(a, out, 0xfffd),
        0x80...0x9f => try scalar(a, out, c1[cp - 0x80]),
        1...8, 11, 14...31, 127, 0xfdd0...0xfdef => {},
        else => if (cp & 0xffff < 0xfffe) try scalar(a, out, cp),
    }
    return end + @as(usize, @intFromBool(end < text.len and text[end] == ';'));
}

fn named(a: Allocator, out: *Bytes, text: Text) !usize {
    var lines = std.mem.tokenizeScalar(u8, @embedFile("entities.txt"), '\n');
    while (lines.next()) |line| {
        if (line[0] != text[0]) continue;
        var entries = std.mem.tokenizeScalar(u8, line, ' ');
        var longest: usize = 0;
        var codes: Text = "";
        while (entries.next()) |entry| {
            const n = std.mem.findScalar(u8, entry, '=').?;
            if (n > longest and std.mem.startsWith(u8, text, entry[0..n])) {
                longest = n;
                codes = entry[n + 1 ..];
            }
        }
        var it = std.mem.tokenizeScalar(u8, codes, ',');
        while (it.next()) |code| try scalar(a, out, try std.fmt.parseInt(u21, code, 16));
        return longest;
    }
    return 0;
}

pub fn append(a: Allocator, out: *Bytes, raw: Text) !void {
    var text = raw;
    while (std.mem.findScalar(u8, text, '&')) |i| {
        try out.appendSlice(a, text[0..i]);
        text = text[i + 1 ..];
        const n = if (text.len == 0) 0 else if (text[0] == '#') try numeric(a, out, text) else try named(a, out, text);
        if (n == 0) try out.append(a, '&');
        text = text[n..];
    }
    try out.appendSlice(a, text);
}
