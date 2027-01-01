//! dots.tts.edit template and preparation of the source and speaker recordings.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Text = []const u8;
const markup = @import("markup.zig");
pub const target = markup.target;
pub const trim = markup.trim;
pub const samples_per_patch = 7680;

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

test "dots_tts_edit renders speech-mlx target fragments, entities and word boundaries" {
    var pool = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer pool.deinit();
    const cases = [_][2]Text{
        .{ "<emo type='happy'>It&#39;s fine</emo>", "It's fine" },
        .{ "<emo>&apos;Hi&#x2019; &amp; &#128512; &copy; &NotEqualTilde;</emo>", "'Hi’ & 😀 © ≂̸" },
        .{ "&amp;lt; &unknown; &#0; &#x80; &copy", "&lt; &unknown; � € ©" },
        .{ "well-<ins>known</ins>", "well-known" },
        .{ "well<ins>-</ins>known", "well-known" },
        .{ "don<ins>&#39;</ins>t", "don't" },
        .{ "I’<ins>ll</ins>  go !", "I’ll go!" },
        .{ "I'<ins>like</ins> that", "I' like that" },
        .{ "he<ins>&rsquo;s</ins> here", "he’s here" },
        .{ "we<ins>re<del>x</del>ally</ins>can", "we really can" },
        .{ " \n<emo>One  two\t!</emo>  ", "One  two\t!" },
        .{ " \n<emo>One  two\t!</emo><del>x</del>　three &nbsp;？", "One two! three？" },
        .{ "你好 <ins>世界</ins> ！", "你好世界！" },
        .{ "Привет, <ins>мир</ins>!", "Привет,мир!" },
        .{ "a<del>x</del>б", "a б" },
        .{ "A<sub notarg='wrong' TARG = 'B&amp;C'>Z</SUB>D", "A B&C D" },
        .{ "f<emo>o</emo>o<ins>bar</ins>baz", "foo bar baz" },
        .{ "a<sub targ='new'><ins>old</ins></sub>b", "a new b" },
        .{ "<SUB　count=2　TARG　=　'you'>me</SUB>", "you" },
    };
    for (cases) |case| try std.testing.expectEqualStrings(case[1], try target(pool.allocator(), case[0]));
}

test "dots_tts_edit rejects malformed substitution attributes and decoded control tokens" {
    var pool = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer pool.deinit();
    for ([_]Text{
        "<sub notarg='x'>y</sub>", "<sub targ=x>y</sub>", "<sub targ='x>y</sub>",
        "<sub target='x'>y</sub>", "yes<del><sub>bad</sub></del>", "&#60;|audio_gen_span|&#62;",
    }) |instruction| try std.testing.expectError(error.InvalidInstruction, target(pool.allocator(), instruction));
}
