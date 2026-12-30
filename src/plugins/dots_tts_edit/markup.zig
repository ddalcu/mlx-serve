//! Render the plain target independently of the raw instruction tokens in the edit prompt.
const std = @import("std");
const entities = @import("entities.zig");
const unicode = @import("../../sdk/tokenizer/unicode_cat.zig");
const Text = []const u8;
const Bytes = std.ArrayList(u8);
const Allocator = std.mem.Allocator;

fn space(cp: u21) bool {
    return @import("../../sdk/tokenizer/pretokenize.zig").isWhitespaceCp(cp) or (cp >= 0x1c and cp <= 0x1f);
}

pub fn trim(text: Text) Text {
    var it = std.unicode.Utf8View.initUnchecked(text).iterator();
    var start = text.len;
    var end: usize = 0;
    while (it.nextCodepointSlice()) |s| {
        if (space(std.unicode.utf8Decode(s) catch unreachable)) continue;
        start = @min(start, it.i - s.len);
        end = it.i;
    }
    return if (end == 0) "" else text[start..end];
}

fn suffix(right: Text) bool {
    for ([_]Text{ "s", "t", "re", "ve", "ll", "d", "m" }) |s| {
        if (!std.ascii.startsWithIgnoreCase(right, s)) continue;
        var it = std.unicode.Utf8View.initUnchecked(right[s.len..]).iterator();
        const next = it.nextCodepoint() orelse return true;
        return next != '_' and switch (unicode.category(next)) {
            .other, .mark => true,
            else => false,
        };
    }
    return false;
}

const word = std.ascii.isAlphanumeric;

fn internal(left: Text, right: Text) bool {
    if (left.len == 0 or right.len == 0) return false;
    const last = left[left.len - 1];
    if ((right[0] == '-' or right[0] == '\'') and right.len > 1)
        return word(last) and word(right[1]);
    if ((last == '-' or last == '\'') and left.len > 1)
        return word(left[left.len - 2]) and word(right[0]) and (last == '-' or suffix(right));
    return false;
}

fn attaches(left: Text, part: Text, right: Text) bool {
    if (left.len == 0 or right.len == 0 or part.len != 1) return false;
    const last = left[left.len - 1];
    if (!word(last)) return false;
    return switch (part[0]) {
        '-' => word(right[0]),
        '\'' => suffix(right) or last == 's' or last == 'S',
        else => false,
    };
}

fn visible(a: Allocator, text: Text) !Text {
    if (std.mem.findScalar(u8, text, '<') == null and std.mem.find(u8, text, "’") == null) return text;
    const open = try std.mem.replaceOwned(u8, a, text, "<q>", "");
    const close = try std.mem.replaceOwned(u8, a, open, "</q>", "");
    return std.mem.replaceOwned(u8, a, close, "’", "'");
}

fn normalize(a: Allocator, text: Text, cuts: []const usize) !Text {
    const Part = struct { raw: Text, edge: Text };
    var parts: std.ArrayList(Part) = .empty;
    var first: usize = 0;
    for (cuts) |end| {
        const part = trim(text[first..end]);
        first = end;
        if (part.len > 0) try parts.append(a, .{ .raw = part, .edge = try visible(a, part) });
    }
    var joined: Bytes = .empty;
    var left: Text = "";
    for (parts.items, 0..) |part, i| {
        var next: Text = "";
        for (parts.items[i + 1 ..]) |following| {
            if (following.edge.len == 0) continue;
            next = following.edge;
            break;
        }
        const right = part.edge;
        if (attaches(left, right, next)) {
            left = try std.mem.concat(a, u8, &.{ left, right });
        } else {
            const ascii = (left.len > 0 and word(left[left.len - 1])) or (right.len > 0 and word(right[0]));
            if (i != 0 and ascii and !internal(left, right)) try joined.append(a, ' ');
            left = right;
        }
        try joined.appendSlice(a, part.raw);
    }
    var out: Bytes = .empty;
    var it = std.unicode.Utf8View.initUnchecked(joined.items).iterator();
    var pending = false;
    while (it.nextCodepointSlice()) |s| {
        const cp = std.unicode.utf8Decode(s) catch unreachable;
        if (space(cp)) {
            pending = true;
            continue;
        }
        if (pending) switch (cp) {
            ',', '.', ';', ':', '!', '?', '，', '。', '？', '！', '；', '：' => {},
            else => try out.append(a, ' '),
        };
        pending = false;
        try out.appendSlice(a, s);
    }
    return out.items;
}

fn fieldEnd(text: Text, comptime extra: Text) usize {
    var it = std.unicode.Utf8View.initUnchecked(text).iterator();
    while (it.nextCodepointSlice()) |s| {
        const cp = std.unicode.utf8Decode(s) catch unreachable;
        if (space(cp) or (cp < 128 and std.mem.findScalar(u8, extra, @intCast(cp)) != null)) return it.i - s.len;
    }
    return text.len;
}

fn substitution(attrs: Text) !Text {
    var rest = attrs;
    while (rest.len > 0) {
        rest = trim(rest);
        if (rest.len == 0) break;
        if (rest[0] == ',') {
            rest = rest[1..];
            continue;
        }
        const n = fieldEnd(rest, "=,");
        const key = rest[0..n];
        rest = trim(rest[n..]);
        if (rest.len == 0 or rest[0] != '=') continue;
        rest = trim(rest[1..]);
        if (rest.len == 0) break;
        if (rest[0] != '"' and rest[0] != '\'') {
            rest = rest[fieldEnd(rest, ",")..];
            continue;
        }
        const end = std.mem.findScalarPos(u8, rest, 1, rest[0]) orelse return error.InvalidInstruction;
        if (std.ascii.eqlIgnoreCase(key, "targ")) return rest[1..end];
        rest = rest[end + 1 ..];
    }
    return error.InvalidInstruction;
}

const Frame = struct { name: Text, start: usize, replacement: ?Text };
const eq = std.ascii.eqlIgnoreCase;

fn isEdit(name: Text) bool {
    return eq(name, "ins") or eq(name, "del") or eq(name, "sub");
}

/// A nested insertion is one fragment. Even an empty deletion separates the unchanged runs on either side.
pub fn target(a: Allocator, instruction: Text) !Text {
    if (!std.unicode.utf8ValidateSlice(instruction)) return error.InvalidInstruction;
    var stack: std.ArrayList(Frame) = .empty;
    var cuts: std.ArrayList(usize) = .empty;
    var edits: usize = 0;
    var out: Bytes = .empty;
    var rest = instruction;
    while (rest.len != 0) {
        const n = std.mem.findAny(u8, rest, "<>") orelse rest.len;
        try entities.append(a, &out, rest[0..n]);
        if (n == rest.len) break;
        if (rest[n] != '<') return error.InvalidInstruction;
        rest = rest[n + 1 ..];
        const end = std.mem.findScalar(u8, rest, '>') orelse return error.InvalidInstruction;
        var tag = trim(rest[0..end]);
        rest = rest[end + 1 ..];
        if (tag.len == 0) return error.InvalidInstruction;
        if (tag[0] == '/') {
            const frame = stack.pop() orelse return error.InvalidInstruction;
            if (!eq(frame.name, trim(tag[1..]))) return error.InvalidInstruction;
            if (!isEdit(frame.name)) continue;
            if (frame.replacement) |replacement| {
                out.shrinkRetainingCapacity(frame.start);
                try entities.append(a, &out, replacement);
            }
            edits -= 1;
            if (edits == 0) try cuts.append(a, out.items.len);
            continue;
        }
        const empty = tag[tag.len - 1] == '/';
        if (empty) tag = tag[0 .. tag.len - 1];
        const name = tag[0..fieldEnd(tag, ",")];
        if (empty) {
            if (!eq(name, "pause") and !eq(name, "spk_transfer")) return error.InvalidInstruction;
            continue;
        }
        if (isEdit(name)) {
            if (edits == 0) try cuts.append(a, out.items.len);
            edits += 1;
        } else if (!eq(name, "emo") and !eq(name, "pitch") and !eq(name, "rate") and !eq(name, "enhance") and !eq(name, "bg")) {
            return error.InvalidInstruction;
        }
        try stack.append(a, .{
            .name = name,
            .start = out.items.len,
            .replacement = if (eq(name, "del")) "" else if (eq(name, "sub")) try substitution(tag[name.len..]) else null,
        });
    }
    if (stack.items.len != 0) return error.InvalidInstruction;
    const rendered = if (cuts.items.len == 0) trim(out.items) else blk: {
        try cuts.append(a, out.items.len);
        break :blk try normalize(a, out.items, cuts.items);
    };
    if (rendered.len == 0 or std.mem.find(u8, rendered, "<|") != null) return error.InvalidInstruction;
    return rendered;
}
