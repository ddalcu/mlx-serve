//! What d1-2B adds to D1-3B's prompt (mlx-vlm `d1_lfm3_vl`): set attention, where one row holds the state and up to
//! `d1_set_size` questions and the full layers let the state and each question see each other (a lone question sees
//! every token) while sliding and conv layers stay causal; its calibration; the number grids; the named slot markers.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const trunk_mod = @import("../../sdk/bases/trunk.zig");
const tokenizer_mod = @import("../../sdk/tokenizer/tokenizer.zig");

const A = mlx.mlx_array;
const S = mlx.mlx_stream;

/// `set_masks`' full-layer term over a row's groups (-1 = the state, k = question k) as an additive `[1, 1, T, T]` in
/// bf16: 0 where a token reads the state, is the state, or shares its question; -1e9 elsewhere. One question: all 0.
/// Built on the device from the `[T]` groups: the host never holds the square.
pub fn setMask(groups: []const i32, s: S) !A {
    const n: c_int = @intCast(groups.len);
    const square = [_]c_int{ 1, 1, n, n };
    var several = false;
    for (groups) |g| several = several or g > 1;
    var out = mlx.mlx_array_new();
    if (!several) {
        try mlx.check(mlx.mlx_zeros(&out, &square, 4, .bfloat16, s));
        return out;
    }
    const g = mlx.mlx_array_new_data(groups.ptr, &[_]c_int{n}, 1, .int32);
    defer free(g);
    const gi = try reshape(g, &.{ n, 1 }, s);
    defer free(gi);
    const gj = try reshape(g, &.{ 1, n }, s);
    defer free(gj);
    const zero = mlx.mlx_array_new_int(0);
    defer free(zero);
    var same = mlx.mlx_array_new();
    defer free(same);
    try mlx.check(mlx.mlx_equal(&same, gi, gj, s));
    var state_i = mlx.mlx_array_new();
    defer free(state_i);
    try mlx.check(mlx.mlx_less(&state_i, gi, zero, s));
    var state_j = mlx.mlx_array_new();
    defer free(state_j);
    try mlx.check(mlx.mlx_less(&state_j, gj, zero, s));
    var either = mlx.mlx_array_new();
    defer free(either);
    try mlx.check(mlx.mlx_logical_or(&either, same, state_i, s));
    var allowed = mlx.mlx_array_new();
    defer free(allowed);
    try mlx.check(mlx.mlx_logical_or(&allowed, either, state_j, s));
    const open_ = try bf16(0, s);
    defer free(open_);
    const shut = try bf16(-1e9, s);
    defer free(shut);
    var flat = mlx.mlx_array_new();
    defer free(flat);
    try mlx.check(mlx.mlx_where(&flat, allowed, open_, shut, s));
    try mlx.check(mlx.mlx_reshape(&out, flat, &square, 4, s));
    return out;
}

fn bf16(x: f32, s: S) !A {
    const f = mlx.mlx_array_new_float(x);
    defer free(f);
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&out, f, .bfloat16, s));
    return out;
}

fn reshape(x: A, shape: []const c_int, s: S) !A {
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_reshape(&out, x, shape.ptr, shape.len, s));
    return out;
}

fn free(x: A) void {
    _ = mlx.mlx_array_free(x);
}

/// The final-normed hidden rows `[1, T, H]` of one packed row under set attention, evaluated.
pub fn forwardRow(a: std.mem.Allocator, trunk: *trunk_mod.Trunk, ids: []const u32, groups: []const i32, media: A) !A {
    var cache = try trunk_mod.Cache.init(a, trunk.parsed.shell.num_hidden_layers);
    defer cache.deinit();
    const mask = try setMask(groups, trunk.s);
    defer _ = mlx.mlx_array_free(mask);
    const shape = [_]c_int{ 1, @intCast(ids.len) };
    const arr = mlx.mlx_array_new_data(ids.ptr, &shape, 2, .uint32);
    defer _ = mlx.mlx_array_free(arr);
    const h = try trunk.forward(&cache, arr, .{ .mask_add = mask, .mask_add_global_only = true, .media = media });
    errdefer _ = mlx.mlx_array_free(h);
    try mlx.check(mlx.mlx_array_eval(h));
    return h;
}

/// `calibration.json`: a temperature per question bucket (else `default`) for noul, choice and score, and monotone
/// tables for the typed answers (`multiple`, `estimate`). None = temperature 1, no tables.
pub const Calibration = struct {
    parsed: ?std.json.Parsed(std.json.Value) = null,

    pub fn parse(a: std.mem.Allocator, bytes: []const u8) !Calibration {
        const p = try std.json.parseFromSlice(std.json.Value, a, bytes, .{});
        errdefer p.deinit();
        if (p.value != .object) return error.D1BadCalibration;
        return .{ .parsed = p };
    }

    pub fn deinit(self: *Calibration) void {
        if (self.parsed) |p| p.deinit();
    }

    fn get(self: *const Calibration, key: []const u8) ?std.json.Value {
        const p = self.parsed orelse return null;
        return p.value.object.get(key);
    }

    /// The temperature of `bucket` (`calibration.bucket`).
    pub fn temperature(self: *const Calibration, name: []const u8) f64 {
        if (self.get("temperatures")) |t| if (t == .object) if (t.object.get(name)) |v| if (number(v)) |x| return x;
        if (self.get("default")) |v| if (number(v)) |x| return x;
        return 1.0;
    }

    fn knots(self: *const Calibration, name: []const u8) []const std.json.Value {
        const t = self.get("tables") orelse return &.{};
        if (t != .object) return &.{};
        const v = t.object.get(name) orelse return &.{};
        return if (v == .array) v.array.items else &.{};
    }

    /// `value` through table `name` (`calibration.through`).
    pub fn through(self: *const Calibration, name: []const u8, value: f64) f64 {
        return interpolate(self.knots(name), value, false);
    }

    /// The level whose observed share is `share`: table `name` read backwards (`Calibration.level`).
    pub fn level(self: *const Calibration, name: []const u8, share: f64) f64 {
        return interpolate(self.knots(name), share, true);
    }
};

/// The question bucket a temperature is keyed by (`calibration.bucket`).
pub fn bucket(buf: []u8, kind: enum { noul, choice, score }, k: usize) []const u8 {
    return switch (kind) {
        .noul => "noul",
        .score => std.fmt.bufPrint(buf, "score:{d}", .{k}) catch unreachable,
        .choice => if (k <= 3) "choice:small" else if (k <= 8) "choice:mid" else if (k <= 26) "choice:large" else "choice:inventory",
    };
}

fn number(v: std.json.Value) ?f64 {
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => null,
    };
}

/// `calibration.through` over increasing `[raw, calibrated]` knots (`swap`: `[calibrated, raw]`): linear between
/// them, flat past the ends; no knots = `value`.
fn interpolate(knots: []const std.json.Value, value: f64, swap: bool) f64 {
    if (knots.len == 0) return value;
    const at = struct {
        fn f(k: std.json.Value, col: usize) f64 {
            if (k != .array or k.array.items.len != 2) return std.math.nan(f64);
            return number(k.array.items[col]) orelse std.math.nan(f64);
        }
    }.f;
    const x: usize = @intFromBool(swap);
    const y: usize = 1 - x;
    var i: usize = 0; // bisect_left
    while (i < knots.len and at(knots[i], x) < value) i += 1;
    if (i == 0) return at(knots[0], y);
    if (i == knots.len) return at(knots[knots.len - 1], y);
    const ax = at(knots[i - 1], x);
    const bx = at(knots[i], x);
    const ay = at(knots[i - 1], y);
    const by = at(knots[i], y);
    return ay + (value - ax) * (by - ay) / (bx - ax);
}

/// An estimate's grid (`grid.Grid`): `size` equally spaced values from `low` to `high`, the last exactly `high`.
pub const Grid = struct {
    low: f64,
    high: f64,
    size: u32,
    /// `high` as the request wrote it: the last value prints as Python prints that number (an int stays one).
    high_text: []const u8 = "",

    pub fn step(g: Grid) f64 {
        return (g.high - g.low) / @as(f64, @floatFromInt(g.size - 1));
    }

    pub fn value(g: Grid, i: usize) f64 {
        return if (i + 1 == g.size) g.high else g.low + @as(f64, @floatFromInt(i)) * g.step();
    }

    pub const Read = struct { median: usize, p10: usize, p90: usize };

    /// The median and the central 80% interval as value indices (`Grid.read`); `cal`'s `estimate` table gives the
    /// level each quantile is read at.
    pub fn read(g: Grid, probs: []const f64, cal: *const Calibration) Read {
        var total: f64 = 0;
        for (probs) |p| total += p;
        const levels = [3]f64{ cal.level("estimate", 0.1), cal.level("estimate", 0.5), cal.level("estimate", 0.9) };
        var got = [3]?usize{ null, null, null };
        var mass: f64 = 0;
        for (probs, 0..) |p, i| {
            mass += p / total;
            for (levels, &got) |q, *slot| if (slot.* == null and mass >= q) {
                slot.* = i;
            };
        }
        const last = g.size - 1;
        return .{ .p10 = got[0] orelse last, .median = got[1] orelse last, .p90 = got[2] orelse last };
    }
};

/// `text` with every special token of `tok` broken by a zero-width space after its first character (`prompt.plain`),
/// so a caller's `<|im_end|>` stays text; repeated until no special is left.
pub fn plain(a: std.mem.Allocator, tok: *const tokenizer_mod.Tokenizer, text: []const u8) ![]u8 {
    const ZWSP = "\u{200b}";
    var cur = try a.dupe(u8, text);
    errdefer a.free(cur);
    while (true) {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        var n: usize = 0;
        var i: usize = 0;
        while (i < cur.len) {
            var best: []const u8 = "";
            for (tok.flagged_specials) |f| {
                const c = f.content;
                if ((std.unicode.utf8CountCodepoints(c) catch c.len) > 1 and c.len > best.len and std.mem.indexOf(u8, c, ZWSP) == null and std.mem.startsWith(u8, cur[i..], c)) best = c;
            }
            if (best.len == 0) {
                try out.append(a, cur[i]);
                i += 1;
                continue;
            }
            const first = std.unicode.utf8ByteSequenceLength(best[0]) catch 1;
            try out.appendSlice(a, best[0..first]);
            try out.appendSlice(a, ZWSP);
            try out.appendSlice(a, best[first..]);
            i += best.len;
            n += 1;
        }
        a.free(cur);
        cur = try out.toOwnedSlice(a);
        if (n == 0) return cur;
    }
}

/// `prompt.marked_suffix`'s slot offsets: for each byte offset in `ends` (just past a marker's colon), the token of
/// `text`'s encoding that holds the colon, counted back from the last token (0 = the last). The colon may share its
/// token with the whitespace after it, never with more text.
pub fn markerSlots(a: std.mem.Allocator, tok: *const tokenizer_mod.Tokenizer, text: []const u8, ends: []const usize) ![]i32 {
    const ids = try tok.encode(a, text);
    defer a.free(ids);
    const stops = try a.alloc(usize, ids.len);
    defer a.free(stops);
    var at: usize = 0;
    for (ids, stops) |id, *stop| {
        const piece = try tok.decode(a, &.{id}, false);
        defer a.free(piece);
        at += piece.len;
        stop.* = at;
    }
    if (at != text.len) return error.D1SlotMarker;
    const out = try a.alloc(i32, ends.len);
    errdefer a.free(out);
    for (ends, out) |c, *o| {
        var i: usize = 0;
        while (stops[i] < c) i += 1; // the token holding byte c - 1
        const start = if (i == 0) 0 else stops[i - 1];
        const ws = " \t\r\n";
        if (std.mem.trim(u8, text[c..stops[i]], ws).len != 0) return error.D1SlotMarker;
        if (!std.mem.endsWith(u8, std.mem.trimEnd(u8, text[start..stops[i]], ws), ":")) return error.D1SlotMarker;
        o.* = @as(i32, @intCast(i)) - @as(i32, @intCast(ids.len)) + 1;
    }
    return out;
}

/// Python's `format(x, "g")`: six significant digits, trailing zeros dropped, exponent form below 1e-4 or from 1e6.
pub fn fmtG(a: std.mem.Allocator, out: *std.ArrayList(u8), x: f64) !void {
    if (x == 0) return out.appendSlice(a, if (std.math.signbit(x)) "-0" else "0");
    var buf: [64]u8 = undefined;
    const sci = try std.fmt.bufPrint(&buf, "{e:.5}", .{x});
    const e_at = std.mem.indexOfScalar(u8, sci, 'e').?;
    const exp = try std.fmt.parseInt(i32, sci[e_at + 1 ..], 10);
    if (exp < -4 or exp >= 6) {
        try out.appendSlice(a, trimZeros(sci[0..e_at]));
        try out.print(a, "e{c}{d:0>2}", .{ @as(u8, if (exp < 0) '-' else '+'), @abs(exp) });
        return;
    }
    var fbuf: [64]u8 = undefined;
    const digits: usize = @intCast(5 - exp);
    const fixed = try std.fmt.bufPrint(&fbuf, "{d:.[1]}", .{ x, digits });
    try out.appendSlice(a, trimZeros(fixed));
}

fn trimZeros(s: []const u8) []const u8 {
    if (std.mem.indexOfScalar(u8, s, '.') == null) return s;
    return std.mem.trimEnd(u8, std.mem.trimEnd(u8, s, "0"), ".");
}

// ── tests ──

const testing = std.testing;

test "d1 set mask: the state and each question see each other, questions not each other; one question sees all" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const groups = [_]i32{ -1, -1, 1, 2 };
    const m = try setMask(&groups, s);
    defer _ = mlx.mlx_array_free(m);
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_astype(&f, m, .float32, s));
    try mlx.check(mlx.mlx_array_eval(f));
    const v = mlx.mlx_array_data_float32(f).?[0..16];
    const want = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1e9, 0, 0, -1e9, 0 };
    for (want, v) |w, g| try testing.expectApproxEqRel(w, g, 1e-2);
    const lone = try setMask(&[_]i32{ -1, 1, 1 }, s);
    defer _ = mlx.mlx_array_free(lone);
    var lf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(lf);
    try mlx.check(mlx.mlx_astype(&lf, lone, .float32, s));
    try mlx.check(mlx.mlx_array_eval(lf));
    for (mlx.mlx_array_data_float32(lf).?[0..9]) |x| try testing.expectEqual(@as(f32, 0), x);
}

test "d1 calibration: a bucket's temperature else the default; tables interpolate and read backwards" {
    const a = testing.allocator;
    var cal = try Calibration.parse(a,
        \\{"default":1.5,"temperatures":{"noul":2},"tables":{"multiple":[[0.2,0.1],[0.6,0.5],[1.0,0.9]]}}
    );
    defer cal.deinit();
    var b: [32]u8 = undefined;
    try testing.expectEqual(@as(f64, 2), cal.temperature(bucket(&b, .noul, 2)));
    try testing.expectEqual(@as(f64, 1.5), cal.temperature(bucket(&b, .score, 5)));
    try testing.expectEqualStrings("score:5", bucket(&b, .score, 5));
    try testing.expectEqualStrings("choice:inventory", bucket(&b, .choice, 40));
    try testing.expectApproxEqAbs(@as(f64, 0.3), cal.through("multiple", 0.4), 1e-12);
    try testing.expectEqual(@as(f64, 0.1), cal.through("multiple", 0.0));
    try testing.expectEqual(@as(f64, 0.9), cal.through("multiple", 2.0));
    try testing.expectApproxEqAbs(@as(f64, 0.4), cal.level("multiple", 0.3), 1e-12);
    try testing.expectEqual(@as(f64, 0.7), cal.through("absent", 0.7));
    const none: Calibration = .{};
    try testing.expectEqual(@as(f64, 1), none.temperature("noul"));
}

test "d1 grid: values end exactly at high; the median and interval read the cumulative mass" {
    const g: Grid = .{ .low = 0, .high = 1, .size = 4 };
    try testing.expectApproxEqAbs(@as(f64, 1.0 / 3.0), g.value(1), 1e-15);
    try testing.expectEqual(@as(f64, 1), g.value(3));
    const none: Calibration = .{};
    const r = g.read(&.{ 0.05, 0.5, 0.3, 0.15 }, &none);
    try testing.expectEqual(Grid.Read{ .p10 = 1, .median = 1, .p90 = 3 }, r);
}

test "d1 fmtG: Python's general format" {
    const a = testing.allocator;
    const cases = [_]struct { f64, []const u8 }{
        .{ 0, "0" },          .{ 10, "10" },       .{ 0.5, "0.5" },        .{ 2.5e-5, "2.5e-05" },
        .{ 1234567, "1.23457e+06" }, .{ 100000, "100000" }, .{ 1.0 / 127.0, "0.00787402" }, .{ -3.25, "-3.25" },
    };
    for (cases) |c| {
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(a);
        try fmtG(a, &out, c[0]);
        try testing.expectEqualStrings(c[1], out.items);
    }
}

/// The worst cosine over `rows` rows of `ours` `[1, rows, h]` against the f32 reference `ref`.
fn worstRowCos(a: std.mem.Allocator, ours: A, ref: []const f32, rows: usize) !f64 {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_astype(&f, ours, .float32, s));
    try mlx.check(mlx.mlx_array_eval(f));
    const got = try a.dupe(f32, mlx.mlx_array_data_float32(f).?[0..ref.len]);
    defer a.free(got);
    const h = ref.len / rows;
    var worst: f64 = 1;
    for (0..rows) |r| {
        var dot: f64 = 0;
        var nx: f64 = 0;
        var ny: f64 = 0;
        for (got[r * h ..][0..h], ref[r * h ..][0..h]) |x, y| {
            dot += @as(f64, x) * y;
            nx += @as(f64, x) * x;
            ny += @as(f64, y) * y;
        }
        worst = @min(worst, dot / @sqrt(nx * ny));
    }
    return worst;
}

// Bar (lfm3's proof bar): every hidden row of a packed and a lone row at cos > 0.999 against mlx-vlm's set masks
// (`tests/dump_d1_set_fixtures.py`, f32 CPU); the same rows under plain causal attention must miss it.
test "d1 set attention: the tiny LFM3's packed and lone rows match mlx-vlm's set masks" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const lfm3 = @import("../lfm3/plugin.zig");
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = @embedFile("../lfm3/fixtures/tiny/config.json") });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = @embedFile("../lfm3/fixtures/tiny/model.safetensors") });
    var pbuf: [512]u8 = undefined;
    const dir = pbuf[0..try tmp.dir.realPath(io, &pbuf)];
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var trunk = try trunk_mod.Trunk.parse(io, a, dir, &.{&lfm3.table}, "{}");
    try trunk.load(io, a, dir, s, null);
    defer trunk.close(true);

    const Row = struct { ids: []const u32, groups: []const i32 };
    const rows = try std.json.parseFromSlice(std.json.ArrayHashMap(Row), a, @embedFile("fixtures/set/rows.json"), .{ .ignore_unknown_fields = true });
    defer rows.deinit();
    inline for (.{ "packed", "lone" }) |name| {
        const row = rows.value.map.get(name).?;
        const bytes = @embedFile("fixtures/set/" ++ name ++ "_hidden.f32");
        const ref = @as([*]const f32, @ptrCast(@alignCast(bytes.ptr)))[0 .. bytes.len / 4];
        const h = try forwardRow(a, &trunk, row.ids, row.groups, .{ .ctx = null });
        defer _ = mlx.mlx_array_free(h);
        try testing.expect(try worstRowCos(a, h, ref, row.ids.len) > 0.999);

        var cache = try trunk_mod.Cache.init(a, trunk.parsed.shell.num_hidden_layers);
        defer cache.deinit();
        const ids = mlx.mlx_array_new_data(row.ids.ptr, &[_]c_int{ 1, @intCast(row.ids.len) }, 2, .uint32);
        defer _ = mlx.mlx_array_free(ids);
        const causal = try trunk.forward(&cache, ids, .{});
        defer _ = mlx.mlx_array_free(causal);
        try testing.expect(try worstRowCos(a, causal, ref, row.ids.len) < 0.99);
    }
}

test "d1 plain: a special of two or more characters is broken; a one-character special stays, however many bytes" {
    const a = testing.allocator;
    var tok = tokenizer_mod.Tokenizer.initEmptyForTests(a, .byte_level_bpe);
    tok.flagged_specials = &.{ .{ .id = 1, .content = "<|im_end|>" }, .{ .id = 2, .content = "\u{2581}" } };
    defer tok.deinit();
    defer tok.flagged_specials = &.{};
    const got = try plain(a, &tok, "a<|im_end|>\u{2581}b");
    defer a.free(got);
    try testing.expectEqualStrings("a<\u{200b}|im_end|>\u{2581}b", got);
}
