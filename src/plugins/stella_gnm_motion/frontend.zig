//! The audio frontend, as the reference computes it: a 60 Hz 64-bin Slaney log-mel,
//! the prosody [log_rms, delta, log_f0, vconf] at the motion rate, and a streaming 16/24 kHz resampler with scipy's
//! `resample_poly` filter. Signals are read at absolute sample positions; anything outside them is zero.

const std = @import("std");

pub const sample_rate = 16000;
pub const n_mels = 64;
const n_fft = 512;
const n_bins = n_fft / 2 + 1;
const fft_half = n_fft / 2;
const prosody_win = 640;

/// Windows transformed at once, one per SIMD lane.
const lanes = 4;
const V = @Vector(lanes, f64);

/// Center sample of mel row `j`: round((j + 0.5) * 16000 / 60).
pub fn melCenter(j: u64) i64 {
    return @intCast((800 * (2 * j + 1) + 3) / 6);
}

/// Center sample of motion frame `i` at `fps` (15 or 30): round((i + 0.5) * 16000 / fps).
pub fn frameCenter(i: u64, fps: u32) i64 {
    return @intCast((48000 / fps * (2 * i + 1) + 3) / 6);
}

/// Samples `start..start+out.len` of the signal whose first sample is `base`; zero outside it.
pub fn window(pcm: []const f32, base: u64, start: i64, out: []f32) void {
    const rel = start - @as(i64, @intCast(base));
    const lo: usize = @intCast(std.math.clamp(-rel, 0, @as(i64, @intCast(out.len))));
    const hi: usize = @intCast(std.math.clamp(@as(i64, @intCast(pcm.len)) - rel, @as(i64, @intCast(lo)), @as(i64, @intCast(out.len))));
    @memset(out, 0);
    if (hi > lo) @memcpy(out[lo..hi], pcm[@intCast(rel + @as(i64, @intCast(lo)))..][0 .. hi - lo]);
}

/// The tables the mel front end needs: Hann window, FFT twiddles and the Slaney filters over 50..7600 Hz.
pub const Frontend = struct {
    hann: [n_fft]f32,
    /// exp(-2*pi*i*k / 512) for k < 256: the real-FFT unpack; every other entry serves the 256-point transform.
    cos: [fft_half]f64,
    sin: [fft_half]f64,
    rev: [fft_half]u8,
    /// Filter m covers bins `lo[m]..hi[m]`; its weights sit at `weights[off[m]..]`.
    lo: [n_mels]u16,
    hi: [n_mels]u16,
    off: [n_mels]u16,
    weights: [2 * n_bins]f32,

    pub fn init(f: *Frontend) void {
        for (&f.hann, 0..) |*h, i| h.* = @floatCast(0.5 - 0.5 * @cos(2 * std.math.pi * @as(f64, @floatFromInt(i)) / (n_fft - 1)));
        for (&f.cos, &f.sin, 0..) |*c, *s, k| {
            const a = -2 * std.math.pi * @as(f64, @floatFromInt(k)) / n_fft;
            c.* = @cos(a);
            s.* = @sin(a);
        }
        for (&f.rev, 0..) |*r, i| r.* = @bitReverse(@as(u8, @intCast(i)));
        var freqs: [n_mels + 2]f64 = undefined;
        const m_lo = hzToMel(50);
        const m_hi = hzToMel(7600);
        for (&freqs, 0..) |*x, i| x.* = melToHz(m_lo + (m_hi - m_lo) * @as(f64, @floatFromInt(i)) / (n_mels + 1));
        var used: u16 = 0;
        for (0..n_mels) |m| {
            const lo = freqs[m];
            const mid = freqs[m + 1];
            const hi = freqs[m + 2];
            const enorm = 2.0 / (hi - lo);
            f.off[m] = used;
            f.lo[m] = 0;
            f.hi[m] = 0;
            for (0..n_bins) |k| {
                const hz = @as(f64, sample_rate / 2) * @as(f64, @floatFromInt(k)) / (n_bins - 1);
                const w = @min((hz - lo) / (mid - lo), (hi - hz) / (hi - mid));
                if (w <= 0) continue;
                if (f.hi[m] == 0) f.lo[m] = @intCast(k);
                f.hi[m] = @intCast(k + 1);
                f.weights[used] = @floatCast(w * enorm);
                used += 1;
            }
        }
    }

    /// Raw log10 mel rows `j0..j0+rows.len`. Clip statistics and normalization follow (`normalizeMel`).
    pub fn melRows(f: *const Frontend, pcm: []const f32, base: u64, j0: u64, rows: [][n_mels]f32) void {
        var i: usize = 0;
        while (i < rows.len) : (i += lanes) {
            var re: [fft_half][lanes]f64 = @splat(@splat(0));
            var im: [fft_half][lanes]f64 = @splat(@splat(0));
            const n = @min(lanes, rows.len - i);
            for (0..n) |lane| {
                var x: [n_fft]f32 = undefined;
                window(pcm, base, melCenter(j0 + i + lane) - n_fft / 2, &x);
                for (&x, f.hann) |*s, h| s.* *= h;
                for (0..fft_half) |k| {
                    re[f.rev[k]][lane] = x[2 * k];
                    im[f.rev[k]][lane] = x[2 * k + 1];
                }
            }
            var pw: [n_bins]V = undefined;
            f.power(&re, &im, &pw);
            for (0..n_mels) |m| {
                var acc: V = @splat(0);
                for (pw[f.lo[m]..f.hi[m]], f.weights[f.off[m]..][0 .. f.hi[m] - f.lo[m]]) |p, w| acc += p * @as(V, @splat(w));
                const energy: [lanes]f64 = acc;
                for (energy[0..n], rows[i..][0..n]) |e, *row| row[m] = @floatCast(std.math.log10(@max(e, 1e-7)));
            }
        }
    }

    /// |rfft|^2 of `lanes` windows: a radix-2 transform of the half-size complex signal (bit-reversed on entry), then
    /// the real-input unpack.
    fn power(f: *const Frontend, re: *[fft_half][lanes]f64, im: *[fft_half][lanes]f64, out: *[n_bins]V) void {
        var len: usize = 2;
        while (len <= fft_half) : (len *= 2) {
            const step = n_fft / len;
            var i: usize = 0;
            while (i < fft_half) : (i += len) for (0..len / 2) |j| {
                const wr: V = @splat(f.cos[j * step]);
                const wi: V = @splat(f.sin[j * step]);
                const a = i + j;
                const b = a + len / 2;
                const br: V = re[b];
                const bi: V = im[b];
                const ar: V = re[a];
                const ai: V = im[a];
                const tr = br * wr - bi * wi;
                const ti = br * wi + bi * wr;
                re[b] = ar - tr;
                im[b] = ai - ti;
                re[a] = ar + tr;
                im[a] = ai + ti;
            };
        }
        const half: V = @splat(0.5);
        for (0..n_bins) |k| {
            const a = k % fft_half;
            const b = (fft_half - k) % fft_half;
            const ar: V = re[a];
            const br: V = re[b];
            const ai: V = im[a];
            const bi: V = im[b];
            const er = half * (ar + br);
            const ei = half * (ai - bi);
            const odr = half * (ai + bi);
            const odi = half * (br - ar);
            const wr: V = @splat(if (k < fft_half) f.cos[k] else -1);
            const wi: V = @splat(if (k < fft_half) f.sin[k] else 0);
            const xr = er + odr * wr - odi * wi;
            const xi = ei + odr * wi + odi * wr;
            out[k] = xr * xr + xi * xi;
        }
    }
};

fn hzToMel(hz: f64) f64 {
    return if (hz >= 1000) 15.0 + @log(hz / 1000.0) / (@log(6.4) / 27.0) else hz / (200.0 / 3.0);
}

fn melToHz(mel: f64) f64 {
    return if (mel >= 15) 1000.0 * @exp((@log(6.4) / 27.0) * (mel - 15.0)) else (200.0 / 3.0) * mel;
}

/// Anchor raw log-mel to `top` (the clip's 98th percentile), rounded through f16 as the training data was.
pub fn normalizeMel(rows: [][n_mels]f32, top: f32) void {
    for (rows) |*r| for (r) |*x| {
        x.* = @as(f16, @floatCast(std.math.clamp((x.* - (top - 2.0)) / 2.0, -2.5, 1.5)));
    };
}

/// numpy's linear percentile (`q` in 0..100); reorders `values`, which must not be empty.
pub fn percentile(values: []f32, q: f64) f32 {
    const at = q / 100.0 * @as(f64, @floatFromInt(values.len - 1));
    const k: usize = @intFromFloat(@floor(at));
    var lo: usize = 0;
    var hi: usize = values.len - 1;
    while (lo < hi) {
        const pivot = values[lo + (hi - lo) / 2];
        var i = lo;
        var j = hi;
        while (i <= j) {
            while (values[i] < pivot) i += 1;
            while (values[j] > pivot) j -= 1;
            if (i > j) break;
            std.mem.swap(f32, &values[i], &values[j]);
            i += 1;
            if (j == 0) break;
            j -= 1;
        }
        if (k <= j) hi = j else if (k >= i) lo = i else break;
    }
    const a = values[k];
    if (k + 1 >= values.len) return a;
    var b = values[k + 1];
    for (values[k + 2 ..]) |v| b = @min(b, v);
    return a + @as(f32, @floatCast(at - @floor(at))) * (b - a);
}

/// One motion frame's pitch and energy, before the clip statistics they are read against.
pub const Pitch = struct {
    rms: f32,
    /// Best normalized autocorrelation and its lag at 4 kHz.
    best: f32,
    lag: u8,
};

const first_lag = 10;
const last_lag = 57;

/// Frame `i` at `fps`: RMS over its 40 ms window and the autocorrelation peak between 70 and 400 Hz.
pub fn pitch(pcm: []const f32, base: u64, i: u64, fps: u32) Pitch {
    var x: [prosody_win]f32 = undefined;
    window(pcm, base, frameCenter(i, fps) - prosody_win / 2, &x);
    var sq: f64 = 0;
    for (x) |v| sq += @as(f64, v) * v;
    var w: [prosody_win / 4]f64 = undefined;
    var sum: f64 = 0;
    for (&w, 0..) |*d, k| {
        d.* = (@as(f64, x[4 * k]) + x[4 * k + 1] + x[4 * k + 2] + x[4 * k + 3]) / 4;
        sum += d.*;
    }
    var energy: f64 = 0;
    for (&w) |*d| {
        d.* -= sum / w.len;
        energy += d.* * d.*;
    }
    var out: Pitch = .{ .rms = @floatCast(@sqrt(sq / prosody_win + 1e-10)), .best = -std.math.inf(f32), .lag = first_lag };
    var best: f64 = -std.math.inf(f64);
    for (first_lag..last_lag + 1) |lag| {
        const n = w.len - lag;
        var acc: V = @splat(0);
        var k: usize = 0;
        while (k + lanes <= n) : (k += lanes) acc += @as(V, w[k..][0..lanes].*) * @as(V, w[k + lag ..][0..lanes].*);
        var ac = @reduce(.Add, acc);
        while (k < n) : (k += 1) ac += w[k] * w[k + lag];
        const norm = ac / (energy + 1e-8) - 0.0015 * @as(f64, @floatFromInt(lag));
        if (norm > best) {
            best = norm;
            out.lag = @intCast(lag);
        }
    }
    out.best = @floatCast(best);
    return out;
}

/// log10 of the frame's RMS over the clip's reference level, -4..0.5.
fn logRms(p: Pitch, rms_ref: f32) f32 {
    return std.math.clamp(std.math.log10(@max(p.rms / rms_ref, 1e-4)), -4.0, 0.5);
}

fn voicedEnergy(log_rms: f32) f32 {
    return std.math.clamp((log_rms + 2.0) / 1.2, 0.0, 1.0);
}

/// The frame's fundamental in Hz when it is voiced, else null.
pub fn f0(p: Pitch, rms_ref: f32) ?f32 {
    if (!(p.best > 0.35 and voicedEnergy(logRms(p, rms_ref)) > 0.25)) return null;
    return 4000.0 / @as(f32, @floatFromInt(p.lag));
}

/// Rows [log_rms, delta, log_f0, vconf] for `frames`: `rms_ref` is the clip's 95th percentile RMS, `f0_ref` its
/// median voiced fundamental.
pub fn prosody(frames: []const Pitch, rms_ref: f32, f0_ref: f32, out: [][4]f32) void {
    for (frames, out) |p, *o| {
        const log_rms = logRms(p, rms_ref);
        const hz = f0(p, rms_ref);
        o.* = .{
            log_rms,
            0,
            if (hz) |h| std.math.clamp(std.math.log2(@max(h, 40.0) / f0_ref), -1.0, 1.0) else 0,
            std.math.clamp((p.best - 0.25) / 0.5, 0.0, 1.0) * voicedEnergy(log_rms),
        };
    }
    // numpy.gradient: central differences, one-sided at the ends.
    const n = out.len;
    if (n < 2) return;
    for (out, 0..) |*o, i| {
        const a = out[if (i == 0) 0 else i - 1][0];
        const b = out[if (i + 1 == n) i else i + 1][0];
        o[1] = if (i == 0 or i + 1 == n) b - a else (b - a) / 2;
    }
}

/// scipy's `resample_poly(x, up, down)` (Kaiser beta 5) one chunk at a time: an output leaves once every input it
/// reads has arrived, so the chunked result is the whole-signal one.
pub const Resampler = struct {
    up: u32,
    down: u32,
    half: u32,
    taps: []f32,
    /// Input not yet past every output's reach; `hist.items[0]` is input sample `start`.
    hist: std.ArrayList(f32) = .empty,
    start: u64 = 0,
    total: u64 = 0,
    next: u64 = 0,

    pub fn init(a: std.mem.Allocator, from: u32, to: u32) !Resampler {
        const g = std.math.gcd(from, to);
        const up = to / g;
        const down = from / g;
        const max_rate = @max(up, down);
        const half = 10 * max_rate;
        const taps = try a.alloc(f32, 2 * half + 1);
        const cutoff = 1.0 / @as(f64, @floatFromInt(max_rate));
        var sum: f64 = 0;
        const tmp = try a.alloc(f64, taps.len);
        defer a.free(tmp);
        for (tmp, 0..) |*t, n| {
            const d = @as(f64, @floatFromInt(n)) - @as(f64, @floatFromInt(half));
            const s = if (d == 0) 1.0 else @sin(std.math.pi * cutoff * d) / (std.math.pi * cutoff * d);
            const r = d / @as(f64, @floatFromInt(half));
            t.* = cutoff * s * besselI0(5.0 * @sqrt(@max(0, 1 - r * r))) / besselI0(5.0);
            sum += t.*;
        }
        for (taps, tmp) |*t, v| t.* = @floatCast(v / sum * @as(f64, @floatFromInt(up)));
        return .{ .up = up, .down = down, .half = half, .taps = taps };
    }

    pub fn deinit(r: *Resampler, a: std.mem.Allocator) void {
        a.free(r.taps);
        r.hist.deinit(a);
    }

    /// Append `in`, and to `out` every output now complete; `flush` treats the input as ended (zeros past it).
    pub fn push(r: *Resampler, a: std.mem.Allocator, in: []const f32, flush: bool, out: *std.ArrayList(f32)) !void {
        try r.hist.appendSlice(a, in);
        r.total += in.len;
        const up: u64 = r.up;
        const down: u64 = r.down;
        const end = (r.total * up + down - 1) / down;
        while (r.next < end) : (r.next += 1) {
            const at = r.next * down + r.half;
            if (!flush and at / up >= r.total) break;
            var n = if (r.next * down < r.half) 0 else (r.next * down - r.half + up - 1) / up;
            const stop = @min(at / up + 1, r.total);
            var acc: f64 = 0;
            while (n < stop) : (n += 1) acc += @as(f64, r.hist.items[n - r.start]) * r.taps[at - n * up];
            try out.append(a, @floatCast(acc));
        }
        const keep = if (r.next * down < r.half) 0 else (r.next * down - r.half) / up;
        const drop: usize = @intCast(@min(keep -| r.start, r.hist.items.len));
        r.hist.replaceRangeAssumeCapacity(0, drop, &.{});
        r.start += drop;
    }
};

fn besselI0(x: f64) f64 {
    var sum: f64 = 1;
    var term: f64 = 1;
    for (1..32) |k| {
        term *= (x / 2) / @as(f64, @floatFromInt(k));
        sum += term * term;
    }
    return sum;
}

// ── tests ──

const testing = std.testing;

/// The signal the golden numbers were computed on (the reference's `extract_audio` and `resample_poly`).
fn testSignal(a: std.mem.Allocator, n: usize) ![]f32 {
    const x = try a.alloc(f32, n);
    for (x, 0..) |*s, i| {
        const t: f64 = @floatFromInt(i);
        var v = 0.3 * @sin(2 * std.math.pi * 220.0 * t / 16000.0) + 0.1 * @sin(2 * std.math.pi * 1300.0 * t / 16000.0 + 1);
        if (i >= 5000) v = 0.002 * @sin(t * 1.7);
        if (i >= 2000 and i < 2400) v *= 0.2;
        s.* = @floatCast(v);
    }
    return x;
}

test "stella frontend: log-mel matches the reference" {
    const a = testing.allocator;
    const x = try testSignal(a, 8000);
    defer a.free(x);
    const f = try a.create(Frontend);
    defer a.destroy(f);
    f.init();
    var rows: [28][n_mels]f32 = undefined;
    f.melRows(x, 0, 0, &rows);
    var all: [28 * n_mels]f32 = undefined;
    @memcpy(std.mem.sliceAsBytes(&all), std.mem.sliceAsBytes(&rows));
    normalizeMel(&rows, percentile(&all, 98));
    for ([_]struct { r: usize, c: usize, v: f32 }{
        .{ .r = 0, .c = 0, .v = 0.22729492 },  .{ .r = 0, .c = 5, .v = 0.118652344 },
        .{ .r = 3, .c = 10, .v = -2.5 },       .{ .r = 7, .c = 20, .v = -0.7138672 },
        .{ .r = 9, .c = 3, .v = 1.3291016 },   .{ .r = 12, .c = 40, .v = -2.5 },
        .{ .r = 19, .c = 63, .v = -2.0410156 }, .{ .r = 22, .c = 2, .v = -2.5 },
        .{ .r = 27, .c = 31, .v = -2.5 },
    }) |g| try testing.expectApproxEqAbs(g.v, rows[g.r][g.c], 2e-3);
}

test "stella frontend: prosody matches the reference" {
    const a = testing.allocator;
    const x = try testSignal(a, 8000);
    defer a.free(x);
    var frames: [7]Pitch = undefined;
    for (&frames, 0..) |*p, i| p.* = pitch(x, 0, i, 15);
    var rms: [7]f32 = undefined;
    for (&rms, frames) |*r, p| r.* = p.rms;
    const rms_ref = @max(percentile(&rms, 95), 1e-4);
    var voiced: [7]f32 = undefined;
    var n: usize = 0;
    for (frames) |p| if (f0(p, rms_ref)) |hz| {
        voiced[n] = hz;
        n += 1;
    };
    var out: [7][4]f32 = undefined;
    prosody(&frames, rms_ref, percentile(voiced[0..n], 50), &out);
    const want = [7][4]f32{
        .{ -0.00362488395, 0.00516918395, 0, 1 },
        .{ 0.00154430012, -0.00866418146, 0, 1 },
        .{ -0.0209532473, -0.00258459197, 0, 1 },
        .{ -0.00362488395, -0.0121646663, 0, 1 },
        .{ -0.04528258, -1.09806418, 0, 1 },
        .{ -2.19975328, -1.07728553, 0, 0 },
        .{ -2.19985366, -0.000100374222, 0, 0 },
    };
    for (want, out) |w, g| for (w, g) |wv, gv| try testing.expectApproxEqAbs(wv, gv, 1e-4);
}

test "stella frontend: resampling in chunks matches resample_poly on the whole signal" {
    const a = testing.allocator;
    const x = try testSignal(a, 4800);
    defer a.free(x);
    var r = try Resampler.init(a, 24000, 16000);
    defer r.deinit(a);
    var out: std.ArrayList(f32) = .empty;
    defer out.deinit(a);
    var at: usize = 0;
    for ([_]usize{ 1, 7, 960, 3, 2000 }) |n| {
        try r.push(a, x[at..][0..n], false, &out);
        at += n;
    }
    try r.push(a, x[at..], true, &out);
    try testing.expectEqual(@as(usize, 3200), out.items.len);
    for ([_]struct { i: usize, v: f32 }{
        .{ .i = 0, .v = 0.0751322657 },     .{ .i = 1, .v = 0.140425995 },  .{ .i = 7, .v = 0.244224831 },
        .{ .i = 100, .v = 0.197039157 },    .{ .i = 1000, .v = -0.190932587 }, .{ .i = 1999, .v = 0.200276807 },
        .{ .i = 2500, .v = -0.197039157 },  .{ .i = 3198, .v = -0.130280137 }, .{ .i = 3199, .v = -0.0100835171 },
    }) |g| try testing.expectApproxEqAbs(g.v, out.items[g.i], 2e-6);
}

test "stella frontend: percentile matches numpy's linear rule" {
    var v = [_]f32{ 5, 1, 4, 2, 3, 2 };
    try testing.expectApproxEqAbs(@as(f32, 4.75), percentile(&v, 95), 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 2.5), percentile(&v, 50), 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 1), percentile(&v, 0), 0);
    try testing.expectApproxEqAbs(@as(f32, 5), percentile(&v, 100), 0);
    var one = [_]f32{7};
    try testing.expectEqual(@as(f32, 7), percentile(&one, 98));
}
