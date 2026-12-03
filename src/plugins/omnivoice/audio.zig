//! OmniVoice's waveform post-processing on the CPU, after k2-fsa/OmniVoice (Apache-2.0) `omnivoice/utils/audio.py`
//! and `OmniVoice._post_process_audio`: pauses longer than a second cut to one (pydub `split_on_silence`, 500 ms at
//! -50 dBFS, kept 500 ms either side), edges trimmed to 100 ms of silence, the peak set to half scale, 100 ms linear
//! fades and 100 ms of padding each side. Chunked speech joins with a 100 ms fade out, 100 ms of silence and a 100 ms
//! fade in (`cross_fade_chunks`).

const std = @import("std");

const Allocator = std.mem.Allocator;

pub const sample_rate = 24000;
const per_ms = sample_rate / 1000;

/// -50 dBFS as an RMS amplitude.
const silence_rms: f64 = 0.0031622776601683794;

/// Running sums of x², so any window's RMS is one subtraction.
const Energy = struct {
    sums: []f64,

    fn init(a: Allocator, x: []const f32) !Energy {
        const sums = try a.alloc(f64, x.len + 1);
        sums[0] = 0;
        for (x, 0..) |v, i| sums[i + 1] = sums[i] + @as(f64, v) * @as(f64, v);
        return .{ .sums = sums };
    }

    /// The RMS of samples [ms_lo, ms_hi) in milliseconds (pydub slices at `int(ms * rate / 1000)`); 0 when empty.
    fn rms(e: Energy, ms_lo: usize, ms_hi: usize) f64 {
        const n = e.sums.len - 1;
        const lo = @min(ms_lo * per_ms, n);
        const hi = @min(ms_hi * per_ms, n);
        if (hi <= lo) return 0;
        return @sqrt(@max(0, e.sums[hi] - e.sums[lo]) / @as(f64, @floatFromInt(hi - lo)));
    }
};

/// pydub's `len()`: milliseconds, rounded.
fn lengthMs(n: usize) usize {
    return (n * 1000 + sample_rate / 2) / sample_rate;
}

const Range = struct { lo: i64, hi: i64 };

/// pydub `detect_silence(min_silence_len=500, silence_thresh=-50, seek_step=10)` turned into its non-silent ranges
/// (`detect_nonsilent`), in milliseconds.
fn nonSilent(a: Allocator, e: Energy, len_ms: usize) !std.ArrayList(Range) {
    const win = 500;
    const step = 10;
    var silent: std.ArrayList(Range) = .empty;
    defer silent.deinit(a);
    var out: std.ArrayList(Range) = .empty;
    errdefer out.deinit(a);
    if (len_ms >= win) {
        const last = len_ms - win;
        var prev: ?usize = null;
        var start: usize = 0;
        var i: usize = 0;
        while (true) {
            if (e.rms(i, i + win) <= silence_rms) {
                if (prev) |p| {
                    if (i != p + step and i > p + win) {
                        try silent.append(a, .{ .lo = @intCast(start), .hi = @intCast(p + win) });
                        start = i;
                    }
                } else start = i;
                prev = i;
            }
            if (i == last) break;
            i = @min(i + step, last);
        }
        if (prev) |p| try silent.append(a, .{ .lo = @intCast(start), .hi = @intCast(p + win) });
    }
    const len: i64 = @intCast(len_ms);
    if (silent.items.len == 0) {
        try out.append(a, .{ .lo = 0, .hi = len });
        return out;
    }
    if (silent.items[0].lo == 0 and silent.items[0].hi == len) return out;
    var prev_end: i64 = 0;
    for (silent.items) |s| {
        try out.append(a, .{ .lo = prev_end, .hi = s.lo });
        prev_end = s.hi;
    }
    if (prev_end != len) try out.append(a, .{ .lo = prev_end, .hi = len });
    if (out.items[0].lo == 0 and out.items[0].hi == 0) _ = out.orderedRemove(0);
    return out;
}

/// pydub `detect_leading_silence(silence_threshold=-50, chunk_size=10)` from the front, or from the back.
fn edgeSilenceMs(e: Energy, len_ms: usize, from_back: bool) usize {
    var t: usize = 0;
    while (t < len_ms) : (t += 10) {
        const lo = if (from_back) len_ms -| (t + 10) else t;
        const hi = if (from_back) len_ms - t else @min(t + 10, len_ms);
        if (e.rms(lo, hi) >= silence_rms) break;
    }
    return @min(t, len_ms);
}

/// `remove_silence(mid_sil=500, lead_sil=100, trail_sil=100)`: owned by `a`.
pub fn removeSilence(a: Allocator, x: []const f32) ![]f32 {
    var e = try Energy.init(a, x);
    defer a.free(e.sums);
    const len_ms = lengthMs(x.len);
    var ranges = try nonSilent(a, e, len_ms);
    defer ranges.deinit(a);
    const keep = 500;
    for (ranges.items) |*r| {
        r.lo -= keep;
        r.hi += keep;
    }
    if (ranges.items.len > 1) for (ranges.items[0 .. ranges.items.len - 1], ranges.items[1..]) |*r, *next| {
        if (next.lo < r.hi) {
            r.hi = @divFloor(r.hi + next.lo, 2);
            next.lo = r.hi;
        }
    };
    var joined: std.ArrayList(f32) = .empty;
    defer joined.deinit(a);
    for (ranges.items) |r| {
        const lo: usize = @intCast(@max(0, @min(r.lo, @as(i64, @intCast(len_ms)))));
        const hi: usize = @intCast(@max(0, @min(r.hi, @as(i64, @intCast(len_ms)))));
        try joined.appendSlice(a, x[@min(lo * per_ms, x.len)..@min(hi * per_ms, x.len)]);
    }

    a.free(e.sums);
    e = try Energy.init(a, joined.items);
    const jl = lengthMs(joined.items.len);
    const lead = edgeSilenceMs(e, jl, false) -| 100;
    const trail = edgeSilenceMs(e, jl, true) -| 100;
    const lo = @min(lead * per_ms, joined.items.len);
    const hi = joined.items.len -| @min(trail * per_ms, joined.items.len);
    return a.dupe(f32, if (hi > lo) joined.items[lo..hi] else &.{});
}

/// Peak to 0.5 (no reference clip to match), then `fade_and_pad_audio(0.1, 0.1)`. Owned by `a`; empty stays empty.
pub fn finish(a: Allocator, x: []f32) ![]f32 {
    if (x.len == 0) return a.dupe(f32, x);
    var peak: f32 = 0;
    for (x) |v| peak = @max(peak, @abs(v));
    if (peak > 1e-6) for (x) |*v| {
        v.* = v.* / peak * 0.5;
    };
    const fade = @min(sample_rate / 10, x.len / 2);
    ramp(x[0..fade], false);
    ramp(x[x.len - fade ..], true);
    const pad = sample_rate / 10;
    const out = try a.alloc(f32, x.len + 2 * pad);
    @memset(out, 0);
    @memcpy(out[pad .. pad + x.len], x);
    return out;
}

/// `np.linspace(0, 1, n)` (or 1 to 0) multiplied in.
fn ramp(x: []f32, down: bool) void {
    if (x.len == 0) return;
    const den: f32 = @floatFromInt(@max(1, x.len - 1));
    for (x, 0..) |*v, i| {
        const t = if (x.len == 1) 0 else @as(f32, @floatFromInt(i)) / den;
        v.* *= if (down) 1 - t else t;
    }
}

/// `cross_fade_chunks(silence_duration=0.3)`: owned by `a`; the chunks are faded in place.
pub fn crossFade(a: Allocator, chunks: [][]f32) ![]f32 {
    const fade = sample_rate * 3 / 10 / 3;
    var out: std.ArrayList(f32) = .empty;
    errdefer out.deinit(a);
    for (chunks, 0..) |c, k| {
        if (k > 0) {
            ramp(out.items[out.items.len - @min(fade, out.items.len) ..], true);
            try out.appendNTimes(a, 0, fade);
            ramp(c[0..@min(fade, c.len)], false);
        }
        try out.appendSlice(a, c);
    }
    return out.toOwnedSlice(a);
}

// ── tests ──

const testing = std.testing;

fn tone(a: Allocator, ms: usize, amp: f32) ![]f32 {
    const x = try a.alloc(f32, ms * per_ms);
    for (x, 0..) |*v, i| v.* = amp * @sin(@as(f32, @floatFromInt(i)) * 0.3);
    return x;
}

test "omnivoice audio: a long pause shrinks to one second and the edges to 100 ms" {
    const a = testing.allocator;
    var parts: std.ArrayList(f32) = .empty;
    defer parts.deinit(a);
    const quiet = try a.alloc(f32, 2000 * per_ms);
    defer a.free(quiet);
    @memset(quiet, 0);
    const loud = try tone(a, 400, 0.3);
    defer a.free(loud);
    try parts.appendSlice(a, quiet[0 .. 700 * per_ms]);
    try parts.appendSlice(a, loud);
    try parts.appendSlice(a, quiet);
    try parts.appendSlice(a, loud);
    try parts.appendSlice(a, quiet[0 .. 300 * per_ms]);
    const out = try removeSilence(a, parts.items);
    defer a.free(out);
    // 100 lead + 400 + 1000 (the 2 s pause) + 400 + 100 trail.
    try testing.expectApproxEqAbs(@as(f64, 2000), @as(f64, @floatFromInt(out.len)) / per_ms, 15);

    const short = try tone(a, 300, 0.3);
    defer a.free(short);
    const same = try removeSilence(a, short);
    defer a.free(same);
    try testing.expectEqual(short.len, same.len);
    const silent = try removeSilence(a, quiet);
    defer a.free(silent);
    try testing.expectEqual(@as(usize, 0), silent.len);
}

test "omnivoice audio: finish normalizes to half scale, fades and pads" {
    const a = testing.allocator;
    const x = try tone(a, 500, 0.9);
    defer a.free(x);
    const out = try finish(a, x);
    defer a.free(out);
    try testing.expectEqual(x.len + 2 * 2400, out.len);
    var peak: f32 = 0;
    for (out) |v| peak = @max(peak, @abs(v));
    try testing.expect(peak <= 0.5 + 1e-6 and peak > 0.45);
    try testing.expectEqual(@as(f32, 0), out[2399]);
    try testing.expectEqual(@as(f32, 0), out[2400]);
    try testing.expectEqual(@as(f32, 0), out[out.len - 1]);
}

test "omnivoice audio: chunks join with fades around 100 ms of silence" {
    const a = testing.allocator;
    var c0: [3000]f32 = @splat(1);
    var c1: [3000]f32 = @splat(1);
    var chunks = [_][]f32{ &c0, &c1 };
    const out = try crossFade(a, &chunks);
    defer a.free(out);
    try testing.expectEqual(@as(usize, 3000 + 2400 + 3000), out.len);
    try testing.expectEqual(@as(f32, 1), out[599]);
    try testing.expectEqual(@as(f32, 0), out[2999]);
    try testing.expectEqual(@as(f32, 0), out[4000]);
    try testing.expectEqual(@as(f32, 0), out[5400]);
    try testing.expectEqual(@as(f32, 1), out[out.len - 1]);
}
