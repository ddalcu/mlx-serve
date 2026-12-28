//! Unicode NFC (canonical decomposition, canonical ordering, canonical
//! composition; UAX #15), the HF `NFC` normalizer. Tables: nfc_table.zig.

const std = @import("std");
const table = @import("nfc_table.zig");

const S_BASE = 0xAC00;
const L_BASE = 0x1100;
const V_BASE = 0x1161;
const T_BASE = 0x11A7;
const V_COUNT = 21;
const T_COUNT = 28;
const S_COUNT = 19 * V_COUNT * T_COUNT;

/// `s` in NFC, or null when it is NFC already (always for ASCII) or not
/// valid UTF-8 (left as is). Caller frees a non-null result.
/// No composition takes an ASCII second and ASCII is class 0, so a text normalizes as its non-ASCII stretches do,
/// each with the ASCII starter before it (a following mark may join it); the ASCII between is copied.
pub fn normalize(a: std.mem.Allocator, s: []const u8) !?[]u8 {
    var at = firstAt(s, 0, true) orelse return null;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    var copied: usize = 0;
    while (true) {
        const start = at -| 1;
        const end = firstAt(s, at, false) orelse s.len;
        const view = std.unicode.Utf8View.init(s[start..end]) catch {
            out.deinit(a);
            return null;
        };
        const normalized = if (mayChange(view)) try normalizeWhole(a, view) else null;
        if (normalized) |n| {
            defer a.free(n);
            try out.appendSlice(a, s[copied..start]);
            try out.appendSlice(a, n);
            copied = end;
        }
        at = firstAt(s, end, true) orelse break;
    }
    if (copied == 0) {
        out.deinit(a);
        return null;
    }
    try out.appendSlice(a, s[copied..]);
    return try out.toOwnedSlice(a);
}

/// False only for a run no rule can touch: no decomposition that won't recompose, combining mark or composition's
/// second character (Hangul V and T too). A composite that starts with a second is caught by sharing its block with
/// one, which the every-scalar test holds. One bit per 16 code points; a hit just takes the full path.
fn mayChange(view: std.unicode.Utf8View) bool {
    const blocks = comptime blk: {
        @setEvalBranchQuota(100_000);
        var bits = std.StaticBitSet(0x110000 / 16).empty;
        var composites = std.StaticBitSet(0x110000).empty;
        for (table.comp) |c| {
            composites.set(c[2]);
            bits.set(c[1] / 16);
        }
        for (table.decomp) |d| {
            if (!composites.isSet(d[0])) bits.set(d[0] / 16);
        }
        for (table.ccc) |r| {
            for (r[0] / 16..r[1] / 16 + 1) |b| bits.set(b);
        }
        for (V_BASE..V_BASE + V_COUNT) |cp| bits.set(cp / 16);
        for (T_BASE + 1..T_BASE + T_COUNT) |cp| bits.set(cp / 16);
        break :blk bits;
    };
    var it = view.iterator();
    while (it.nextCodepoint()) |cp| if (blocks.isSet(cp / 16)) return true;
    return false;
}

/// The first index from `from` whose byte is non-ASCII (`high`) or ASCII (`!high`), sixteen bytes a compare.
fn firstAt(s: []const u8, from: usize, high: bool) ?usize {
    const V = @Vector(16, u8);
    var i = from;
    while (i + 16 <= s.len) : (i += 16) {
        const v: V = s[i..][0..16].*;
        const m: u16 = @bitCast(if (high) v >= @as(V, @splat(0x80)) else v < @as(V, @splat(0x80)));
        if (m != 0) return i + @ctz(m);
    }
    while (i < s.len) : (i += 1) if ((s[i] >= 0x80) == high) return i;
    return null;
}

/// Normalize the whole view without the quick check.
fn normalizeWhole(a: std.mem.Allocator, view: std.unicode.Utf8View) !?[]u8 {
    const s = view.bytes;
    var cps: std.ArrayList(u21) = .empty;
    defer cps.deinit(a);
    var it = view.iterator();
    while (it.nextCodepoint()) |cp| try decompose(a, &cps, cp);
    reorder(cps.items);
    const n = compose(cps.items);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.ensureTotalCapacity(a, s.len);
    for (cps.items[0..n]) |cp| {
        var buf: [4]u8 = undefined;
        try out.appendSlice(a, buf[0..try std.unicode.utf8Encode(cp, &buf)]);
    }
    if (std.mem.eql(u8, out.items, s)) {
        out.deinit(a);
        return null;
    }
    return try out.toOwnedSlice(a);
}

fn decompose(a: std.mem.Allocator, out: *std.ArrayList(u21), cp: u21) !void {
    if (cp >= S_BASE and cp < S_BASE + S_COUNT) {
        const i = cp - S_BASE;
        try out.append(a, L_BASE + i / (V_COUNT * T_COUNT));
        try out.append(a, V_BASE + (i % (V_COUNT * T_COUNT)) / T_COUNT);
        if (i % T_COUNT != 0) try out.append(a, T_BASE + i % T_COUNT);
        return;
    }
    const d = decompOf(cp) orelse return out.append(a, cp);
    try decompose(a, out, d[1]);
    if (d[2] != 0) try decompose(a, out, d[2]);
}

/// Stable sort of each run of nonzero-class marks by class (insertion sort: runs are short).
fn reorder(cps: []u21) void {
    var i: usize = 1;
    while (i < cps.len) : (i += 1) {
        const cc = class(cps[i]);
        if (cc == 0) continue;
        var j = i;
        while (j > 0) : (j -= 1) {
            const prev = class(cps[j - 1]);
            if (prev == 0 or prev <= cc) break;
            std.mem.swap(u21, &cps[j], &cps[j - 1]);
        }
    }
}

/// UAX #15 canonical composition in place; returns the new length.
fn compose(cps: []u21) usize {
    if (cps.len == 0) return 0;
    var starter: usize = 0;
    var last: u16 = class(cps[0]);
    if (last != 0) last = 256; // a leading mark has no starter to join
    var n: usize = 1;
    for (cps[1..]) |cp| {
        const cc = class(cp);
        if (pair(cps[starter], cp)) |c| if (last < cc or last == 0) {
            cps[starter] = c;
            continue;
        };
        if (cc == 0) starter = n;
        last = cc;
        cps[n] = cp;
        n += 1;
    }
    return n;
}

fn pair(first: u21, second: u21) ?u21 {
    if (first >= L_BASE and first < L_BASE + 19 and second >= V_BASE and second < V_BASE + V_COUNT)
        return S_BASE + ((first - L_BASE) * V_COUNT + (second - V_BASE)) * T_COUNT;
    if (first >= S_BASE and first < S_BASE + S_COUNT and (first - S_BASE) % T_COUNT == 0 and second > T_BASE and second < T_BASE + T_COUNT)
        return first + (second - T_BASE);
    var lo: usize = 0;
    var hi: usize = table.comp.len;
    while (lo < hi) {
        const mid = (lo + hi) / 2;
        const e = table.comp[mid];
        if (e[0] == first and e[1] == second) return e[2];
        if (e[0] < first or (e[0] == first and e[1] < second)) lo = mid + 1 else hi = mid;
    }
    return null;
}

fn class(cp: u21) u16 {
    var lo: usize = 0;
    var hi: usize = table.ccc.len;
    while (lo < hi) {
        const mid = (lo + hi) / 2;
        const e = table.ccc[mid];
        if (cp < e[0]) hi = mid else if (cp > e[1]) lo = mid + 1 else return @intCast(e[2]);
    }
    return 0;
}

fn decompOf(cp: u21) ?[3]u21 {
    var lo: usize = 0;
    var hi: usize = table.decomp.len;
    while (lo < hi) {
        const mid = (lo + hi) / 2;
        const e = table.decomp[mid];
        if (e[0] == cp) return e;
        if (e[0] < cp) lo = mid + 1 else hi = mid;
    }
    return null;
}

test "nfc: composes, reorders marks, splits precomposed + mark, keeps exclusions" {
    const a = std.testing.allocator;
    // Expected values are Python unicodedata.normalize("NFC", input).
    const cases = [_][2][]const u8{
        .{ "e\u{301}te\u{301} a\u{300} c\u{327}a o\u{302}", "été à ça ô" },
        .{ "e\u{323}\u{302}", "\u{1EC7}" }, // canonical order
        .{ "e\u{302}\u{323}", "\u{1EC7}" }, // non-canonical order: reorder first
        .{ "\u{E9}\u{323}", "\u{1EB9}\u{301}" }, // precomposed + mark: decompose first
        .{ "\u{212B}", "\u{C5}" }, // singleton decomposition
        .{ "\u{958}", "\u{915}\u{93C}" }, // composition exclusion stays split
        .{ "か\u{3099}", "が" },
        .{ "\u{16D67}\u{16D67}", "\u{16D68}" }, // both have combining class zero
        .{ "\u{5D0}\u{5B1}\u{5B0}", "\u{5D0}\u{5B0}\u{5B1}" }, // marks that compose with nothing still reorder
        .{ "\u{1112}\u{1161}\u{11AB}", "한" },
        .{ "하\u{11AB}", "한" },
        .{ "\u{301}e", "\u{301}e" }, // a leading mark does not compose
    };
    for (cases) |c| {
        const got = (try normalize(a, c[0])) orelse c[0];
        defer if (got.ptr != c[0].ptr) a.free(got);
        try std.testing.expectEqualStrings(c[1], got);
    }
}

test "nfc: stable runs need no scratch allocation" {
    for ([_][]const u8{ "déjà vu", "plain ascii", "한국어", "中文", "a→b", "\u{201C}a\u{201D} \u{2014} b\u{2019}s", "\xff\xfe" }) |s|
        try std.testing.expect((try normalize(std.testing.failing_allocator, s)) == null);
}

// What the check passes must be NFC alone and start with nothing that joins or reorders with the text before it.
test "nfc: every scalar the quick check passes is stable beside any other" {
    const a = std.testing.allocator;
    var seconds = std.StaticBitSet(0x110000).empty;
    for (table.comp) |c| seconds.set(c[1]);
    for (V_BASE..V_BASE + V_COUNT) |cp| seconds.set(cp);
    for (T_BASE + 1..T_BASE + T_COUNT) |cp| seconds.set(cp);
    var cps: std.ArrayList(u21) = .empty;
    defer cps.deinit(a);
    for (0..0x110000) |i| {
        if (i >= 0xD800 and i < 0xE000) continue;
        const cp: u21 = @intCast(i);
        var buf: [4]u8 = undefined;
        const len = try std.unicode.utf8Encode(cp, &buf);
        if (mayChange(std.unicode.Utf8View.initUnchecked(buf[0..len]))) continue;
        cps.clearRetainingCapacity();
        try decompose(a, &cps, cp);
        try std.testing.expect(class(cps.items[0]) == 0 and !seconds.isSet(cps.items[0]));
        reorder(cps.items);
        try std.testing.expectEqualSlices(u21, &.{cp}, cps.items[0..compose(cps.items)]);
    }
}

test "nfc: no composition takes an ASCII second, and ASCII has class 0 and no decomposition" {
    for (table.comp) |e| try std.testing.expect(e[1] >= 0x80);
    for (0..0x80) |cp| {
        try std.testing.expectEqual(@as(u16, 0), class(@intCast(cp)));
        try std.testing.expect(decompOf(@intCast(cp)) == null);
    }
}

test "nfc: normalizing the non-ASCII stretches equals normalizing the whole text" {
    const a = std.testing.allocator;
    const pieces = [_][]const u8{
        "a",         "e",        " ",        "\n",       "x1",      "\u{301}", "\u{300}", "\u{323}", "\u{327}",
        "\u{302}",   "\u{E9}",   "\u{C5}",   "\u{212B}", "\u{958}",
        "か",
        "\u{3099}",  "\u{1112}", "\u{1161}", "\u{11AB}",
        "한",
        "—",
        "→",
        "\u{1F600}", "\xff",     "\xe2\x80",
        "ß",
        "\u{1EC7}",
        "하",
        "\u{9C7}",   "\u{9BE}",
    };
    var prng = std.Random.DefaultPrng.init(0x0fc0);
    const r = prng.random();
    var buf: [256]u8 = undefined;
    for (0..20_000) |_| {
        var n: usize = 0;
        const count = r.uintAtMost(usize, 24);
        for (0..count) |_| {
            // mostly ASCII, as prompts are
            const p = if (r.uintLessThan(u8, 3) == 0) pieces[r.uintLessThan(usize, pieces.len)] else pieces[r.uintLessThan(usize, 5)];
            if (n + p.len > buf.len) break;
            @memcpy(buf[n..][0..p.len], p);
            n += p.len;
        }
        const s = buf[0..n];
        const want = if (std.unicode.Utf8View.init(s)) |view| try normalizeWhole(a, view) else |_| null;
        defer if (want) |w| a.free(w);
        const got = try normalize(a, s);
        defer if (got) |g| a.free(g);
        try std.testing.expectEqual(want == null, got == null);
        if (want) |w| try std.testing.expectEqualStrings(w, got.?);
    }
}
