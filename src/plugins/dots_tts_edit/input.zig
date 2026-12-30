//! dots.tts.edit template and preparation of the source and speaker recordings.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Text = []const u8;
const trim_chars = " \n\r\t";
const eql = std.mem.eql;
pub const samples_per_patch = 7680;

pub fn target(a: Allocator, instruction: Text) !Text {
    var stack: [16]Text = undefined;
    var depth: usize = 0;
    var skip: usize = 0;
    var separated = false;
    var out: std.ArrayList(u8) = .empty;
    var remaining = instruction;
    while (remaining.len != 0) {
        var part: Text = "";
        if (remaining[0] != '<') {
            const n = std.mem.findScalar(u8, remaining, '<') orelse remaining.len;
            part = remaining[0..n];
            if (std.mem.findScalar(u8, part, '>') != null) return error.InvalidInstruction;
            remaining = remaining[n..];
            if (skip > 0) continue;
        } else {
            const n = std.mem.findScalar(u8, remaining, '>') orelse return error.InvalidInstruction;
            var tag = std.mem.trim(u8, remaining[1..n], trim_chars);
            remaining = remaining[n + 1 ..];
            if (tag.len == 0) return error.InvalidInstruction;
            if (tag[0] == '/') {
                if (depth == 0) return error.InvalidInstruction;
                depth -= 1;
                const name = stack[depth];
                if (!eql(u8, name, std.mem.trim(u8, tag[1..], trim_chars))) return error.InvalidInstruction;
                if (skip > 0 and depth < skip) skip = 0;
                separated = separated or isEdit(name);
                continue;
            }
            const empty = tag[tag.len - 1] == '/';
            if (empty) tag = tag[0 .. tag.len - 1];
            var fields = std.mem.tokenizeAny(u8, tag, trim_chars ++ ",");
            const name = fields.next() orelse return error.InvalidInstruction;
            if (empty) {
                if (!eql(u8, name, "pause") and !eql(u8, name, "spk_transfer")) return error.InvalidInstruction;
                continue;
            }
            if (depth == stack.len or (!isEdit(name) and !eql(u8, name, "emo") and !eql(u8, name, "pitch") and
                !eql(u8, name, "rate") and !eql(u8, name, "enhance") and !eql(u8, name, "bg"))) return error.InvalidInstruction;
            stack[depth] = name;
            depth += 1;
            if (skip > 0 or !isEdit(name)) continue;
            separated = true;
            if (eql(u8, name, "ins")) continue;
            skip = depth;
            if (eql(u8, name, "del")) continue;
            const start = std.mem.find(u8, tag, "targ") orelse return error.InvalidInstruction;
            var attr = std.mem.trimStart(u8, tag[start + 4 ..], trim_chars);
            if (attr.len == 0 or attr[0] != '=') return error.InvalidInstruction;
            attr = std.mem.trimStart(u8, attr[1..], trim_chars);
            if (attr.len < 2 or (attr[0] != '"' and attr[0] != 39)) return error.InvalidInstruction;
            const end = std.mem.findScalar(u8, attr[1..], attr[0]) orelse return error.InvalidInstruction;
            part = attr[1..][0..end];
        }
        if (separated) {
            const clean = std.mem.trimStart(u8, part, trim_chars);
            const prev = std.mem.trimEnd(u8, out.items, trim_chars);
            if (clean.len == 0) continue;
            out.shrinkRetainingCapacity(prev.len);
            if (prev.len > 0 and (std.ascii.isAlphanumeric(prev[prev.len - 1]) or std.ascii.isAlphanumeric(clean[0])) and
                std.mem.findScalar(u8, ",.;:!?'", clean[0]) == null) try out.append(a, ' ');
            part = clean;
            separated = false;
        }
        while (part.len > 0) {
            inline for (.{ "&amp;", "&quot;", "&#x27;", "&lt;", "&gt;" }, "&\"'<>") |escaped, c| {
                if (std.mem.startsWith(u8, part, escaped)) {
                    try out.append(a, c);
                    part = part[escaped.len..];
                    break;
                }
            } else {
                try out.append(a, part[0]);
                part = part[1..];
            }
        }
    }
    const visible = std.mem.trim(u8, out.items, trim_chars);
    if (depth != 0 or visible.len == 0 or std.mem.find(u8, visible, "<|") != null) return error.InvalidInstruction;
    return visible;
}

fn isEdit(name: Text) bool {
    return eql(u8, name, "ins") or eql(u8, name, "del") or eql(u8, name, "sub");
}

fn besselI0(x: f64) f64 {
    var sum: f64 = 1;
    var term: f64 = 1;
    for (1..34) |i| {
        const k: f64 = @floatFromInt(i);
        term *= (x * x) / (4 * k * k);
        sum += term;
    }
    return sum;
}

// torchaudio uses a Kaiser window for the source, a short Hann window for CAM++.
fn resample(a: Allocator, samples: []const f32, comptime up: bool) ![]const f32 {
    const step = if (up) 1 else 3;
    const phases = if (up) 2 else 1;
    const rolloff: f64 = if (up) 0.95 else 0.99;
    const taps = if (up) 128 else 6;
    const radius: usize = comptime @intFromFloat(@ceil(taps * step / rolloff));
    const width = 2 * radius + step;
    const beta = 14.769656459379492;
    var kernel: [phases][width]f32 = undefined;
    for (&kernel, 0..) |*h, p| for (h, 0..) |*w, i| {
        const dx = (@as(f64, @floatFromInt(i)) - radius) / step - @as(f64, @floatFromInt(p)) / phases;
        const t = std.math.clamp(dx * rolloff, -taps, taps);
        const win = if (up) besselI0(beta * @sqrt(@max(0, 1 - t * t / (taps * taps)))) / besselI0(beta) else std.math.pow(f64, @cos(t * std.math.pi / (2 * taps)), 2);
        const r = t * std.math.pi;
        w.* = @floatCast((if (r == 0) 1 else @sin(r) / r) * win * rolloff / step);
    };
    const pad = try a.alloc(f32, samples.len + width);
    defer a.free(pad);
    @memset(pad, 0);
    @memcpy(pad[radius..][0..samples.len], samples);
    const out = try a.alloc(f32, (samples.len * phases + step - 1) / step);
    for (out, 0..) |*v, i| {
        var sum: f32 = 0;
        const start = i / phases * step;
        for (&kernel[i % phases], pad[start..][0..width]) |w, s| sum += w * s;
        v.* = sum;
    }
    return out;
}

pub fn speaker(a: Allocator, x: []const f32) ![]const f32 {
    return resample(a, x[0..@min(x.len, 480000)], false);
}

pub fn prepare(a: Allocator, samples: []const f32, rate: u32, patch: bool) ![]const f32 {
    const y = if (rate == 24000) try resample(a, samples, true) else samples;
    var peak: f32 = 0;
    for (y) |s| {
        if (!std.math.isFinite(s)) return error.InvalidAudio;
        peak = @max(peak, @abs(s));
    }
    const edge = 12000;
    const threshold = peak * 0.0316227766;
    var start: usize = 0;
    var end = y.len;
    while (start < end and @abs(y[start]) <= threshold) start += 1;
    while (start < end and @abs(y[end - 1]) <= threshold) end -= 1;
    const n = if (peak == 0) edge else end - start + 2 * edge;
    const out = try a.alloc(f32, if (patch) (n + samples_per_patch - 1) / samples_per_patch * samples_per_patch else n);
    @memset(out, 0);
    if (peak > 0) {
        const lead = @min(start, edge);
        const right = @min(end + edge, y.len);
        @memcpy(out[edge - lead ..][0 .. right - start + lead], y[start - lead .. right]);
    }
    return out;
}

test "dots_tts_edit renders the transcript while retaining the raw editing instruction" {
    var pool = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer pool.deinit();
    const a = pool.allocator();
    try std.testing.expectEqualStrings("Привет, мир!", try target(a, "<emo type=\"happy\" level=\"2\">Привет, мир!</emo>"));
    try std.testing.expectEqualStrings("Good morning!", try target(a, "Good <sub targ=\"morning\">evening</sub>!"));
    try std.testing.expectEqualStrings("A new line", try target(a, "A<ins>new</ins><del>bad</del>line"));
    try std.testing.expectError(error.InvalidInstruction, target(a, "<emo>hi</pitch>"));
    try std.testing.expectError(error.InvalidInstruction, target(a, "hi<|audio_gen_span|>"));
    try std.testing.expectError(error.InvalidInstruction, target(a, "<del>everything</del>"));
}

test "dots_tts_edit source edge silences become 250ms and length fills a whole 160ms patch" {
    var pool = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer pool.deinit();
    const a = pool.allocator();
    const x = try prepare(a, &.{ 0, 1, 0, 0 }, 48000, true);
    try std.testing.expectEqual(4 * 7680, x.len);
    try std.testing.expectEqual(@as(f32, 1), x[12000]);
    try std.testing.expectEqual(24001, (try prepare(a, &.{ 0, 1, 0 }, 48000, false)).len);
    try std.testing.expectEqual(15360, (try prepare(a, &.{ 0, 0, 0 }, 24000, true)).len);
}
