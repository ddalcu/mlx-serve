//! The reference's listening master (`acemusic/audio_output.py` `write_wav`), MLX-free: one track gain to -16 LUFS
//! (BS.1770 K-weighting, 400 ms blocks every 100 ms, the absolute and relative gates), then the 4x-oversampled
//! exponential soft knee, then 24-bit PCM. The output is processed in 4-second ranges with the resamplers' 70-sample
//! context on both sides, exactly as the reference writes them, so the ranges join into one continuous waveform.

const std = @import("std");

pub const RATE = 48000;
const BLOCK = RATE * 4;
const HOP = RATE / 10;
const TARGET_LUFS = -16.0;
const CONTEXT = 70;
const TAPS = 271;
const HALF = (TAPS - 1) / 2;

/// BS.1770 K-weighting at 48 kHz, two biquads (b0 b1 b2 a0 a1 a2).
const K_WEIGHT = [2][6]f64{
    .{ 1.53512485958697, -2.69169618940638, 1.19839281085285, 1, -1.69065929318241, 0.73248077421585 },
    .{ 1, -2, 1, 1, -1.99004745483398, 0.99007225036621 },
};

/// The 4x Hann-windowed sinc (width 32, rolloff 0.95): `sinc(p) * cos(clip(p, -32, 32) * pi / 64)^2 * 0.95/4`.
pub const FIR: [TAPS]f32 = blk: {
    @setEvalBranchQuota(100000);
    var h: [TAPS]f32 = undefined;
    for (0..TAPS) |i| {
        const p: f64 = (@as(f64, @floatFromInt(i)) - HALF) * (0.95 / 4.0);
        const sinc: f64 = if (p == 0) 1 else @sin(std.math.pi * p) / (std.math.pi * p);
        const c = @cos(std.math.clamp(p, -32.0, 32.0) * std.math.pi / 64.0);
        h[i] = @floatCast(sinc * c * c * (0.95 / 4.0));
    }
    break :blk h;
};

/// `track_gain`: one stereo gain that brings the gated K-weighted loudness to -16 LUFS (1 for silence).
/// `audio` is interleaved stereo.
pub fn trackGain(a: std.mem.Allocator, audio: []const f32) !f64 {
    const frames = audio.len / 2;
    if (frames == 0) return 1.0;
    var energies: std.ArrayList(f64) = .empty;
    defer energies.deinit(a);
    // sosfilt state: per section, two delay values per channel (direct form II transposed).
    var z: [2][2][2]f64 = @splat(@splat(@splat(0)));
    const short = frames < 4 * HOP;
    var power: std.ArrayList(f64) = .empty;
    defer power.deinit(a);
    var start: usize = 0;
    while (start < frames) : (start += BLOCK) {
        const end = @min(frames, start + BLOCK);
        power.clearRetainingCapacity();
        for (start..end) |f| {
            var sum: f64 = 0;
            for (0..2) |ch| {
                const x0: f64 = audio[2 * f + ch];
                if (!std.math.isFinite(x0)) return error.NonFinitePcm;
                var x = x0;
                for (K_WEIGHT, 0..) |s, si| {
                    const y = s[0] * x + z[si][0][ch];
                    z[si][0][ch] = s[1] * x - s[4] * y + z[si][1][ch];
                    z[si][1][ch] = s[2] * x - s[5] * y;
                    x = y;
                }
                sum += x * x;
            }
            try power.append(a, sum);
        }
        if (short) while (power.items.len < 4 * HOP) try power.append(a, 0);
        const hops = power.items.len / HOP;
        for (0..hops) |h| {
            var m: f64 = 0;
            for (power.items[h * HOP ..][0..HOP]) |p| m += p;
            try energies.append(a, m / HOP);
        }
    }
    if (energies.items.len < 4) return 1.0;
    const floor = std.math.pow(f64, 10, (-70.0 + 0.691) / 10.0);
    var audible: std.ArrayList(f64) = .empty;
    defer audible.deinit(a);
    for (0..energies.items.len - 3) |i| {
        const e = energies.items[i..][0..4];
        const b = e[0] * 0.25 + e[1] * 0.25 + e[2] * 0.25 + e[3] * 0.25;
        if (b > floor) try audible.append(a, b);
    }
    if (audible.items.len == 0) return 1.0;
    var mean: f64 = 0;
    for (audible.items) |b| mean += b;
    mean /= @floatFromInt(audible.items.len);
    var gated: f64 = 0;
    var n: f64 = 0;
    for (audible.items) |b| if (b >= mean * 0.1) {
        gated += b;
        n += 1;
    };
    const loudness = -0.691 + 10 * std.math.log10(gated / n);
    return std.math.pow(f64, 10, (TARGET_LUFS - loudness) / 20);
}

const LANES = 8;
const Lanes = @Vector(LANES, f32);
/// Zeros around a polyphase row: the furthest tap reaches 35 samples either side, and a last vector reads LANES more.
const PAD = 36;

/// The padded length of one polyphase row over `n` samples.
fn rowLen(n: usize) usize {
    return n + 2 * PAD + LANES;
}

/// `soft_clip` on one channel: `resample_poly(x, 4, 1)`, the exponential knee from -2 dBFS toward -0.01 dBFS, then
/// `resample_poly(., 1, 4)` and a clip to [-1, 1]. Polyphase over zero-padded rows, each lane one output sample and
/// its taps summed in the scalar loop's order, so the bits are the scalar form's. `xp` holds `rowLen(n)` floats and
/// `up` four times that.
fn softClip(x: []const f32, xp: []f32, up: []f32, out: []f32) void {
    const n = x.len;
    const row = rowLen(n);
    @memset(xp[0..row], 0);
    @memcpy(xp[PAD..][0..n], x);
    @memset(up[0 .. 4 * row], 0);
    // Up by 4: phase r of up[4k + r] sums 4 FIR[t] x[k + (r + HALF - t) / 4] over t = r + HALF (mod 4).
    for (0..4) |r| {
        const phase = up[r * row ..][0..row];
        var k: usize = 0;
        while (k < n) : (k += LANES) {
            var acc: Lanes = @splat(0);
            var t: usize = (r + HALF) % 4;
            while (t < TAPS) : (t += 4) {
                const at: usize = @intCast(@as(isize, @intCast(PAD + k)) + @divExact(@as(isize, @intCast(r + HALF)) - @as(isize, @intCast(t)), 4));
                acc += @as(Lanes, @splat(4 * FIR[t])) * @as(Lanes, xp[at..][0..LANES].*);
            }
            store(phase[PAD + k ..], acc, n - k);
        }
    }
    const threshold: f32 = @floatCast(std.math.pow(f64, 10, -0.01 / 20.0));
    const knee: f32 = @floatCast(std.math.pow(f64, 10, -2.0 / 20.0));
    const room = threshold - knee;
    for (up[0 .. 4 * row]) |*v| {
        const mag = @abs(v.*);
        if (mag > knee) v.* = std.math.sign(v.*) * (threshold - room * @exp(-(mag - knee) / room));
    }
    // Down by 4: out[i] sums FIR[t] up[4i + HALF - t], which is phase (HALF - t) mod 4 at i + (HALF - t - phase) / 4.
    var i: usize = 0;
    while (i < n) : (i += LANES) {
        var acc: Lanes = @splat(0);
        for (0..TAPS) |t| {
            const back = @as(isize, HALF) - @as(isize, @intCast(t));
            const p: usize = @intCast(@mod(back, 4));
            const at: usize = @intCast(@as(isize, @intCast(p * row + PAD + i)) + @divExact(back - @as(isize, @intCast(p)), 4));
            acc += @as(Lanes, @splat(FIR[t])) * @as(Lanes, up[at..][0..LANES].*);
        }
        const lo: Lanes = @splat(-1);
        const hi: Lanes = @splat(1);
        store(out[i..], @min(@max(acc, lo), hi), n - i);
    }
}

/// The first `left` lanes of `v` (all of them when `left` >= LANES).
fn store(dst: []f32, v: Lanes, left: usize) void {
    const arr: [LANES]f32 = v;
    const m = @min(left, LANES);
    @memcpy(dst[0..m], arr[0..m]);
}

/// The listening master as a 24-bit stereo WAV at 48 kHz (owned by `a`). `audio` is interleaved stereo.
pub fn listeningWav(a: std.mem.Allocator, audio: []const f32) ![]u8 {
    const frames = audio.len / 2;
    const gain: f32 = @floatCast(try trackGain(a, audio));
    const data_len = frames * 6;
    var out = try a.alloc(u8, 44 + data_len);
    errdefer a.free(out);
    writeHeader(out[0..44], @intCast(data_len));
    const span = BLOCK + 2 * CONTEXT;
    const seg = try a.alloc(f32, span);
    defer a.free(seg);
    const xp = try a.alloc(f32, rowLen(span));
    defer a.free(xp);
    const up = try a.alloc(f32, 4 * rowLen(span));
    defer a.free(up);
    const clipped = try a.alloc(f32, span);
    defer a.free(clipped);
    var start: usize = 0;
    while (start < frames) : (start += BLOCK) {
        const end = @min(frames, start + BLOCK);
        const left = start -| CONTEXT;
        const right = @min(frames, end + CONTEXT);
        const len = right - left;
        for (0..2) |ch| {
            for (0..len) |i| seg[i] = audio[2 * (left + i) + ch] * gain;
            softClip(seg[0..len], xp, up, clipped[0..len]);
            for (start..end) |f| {
                const v = @round(@as(f64, clipped[f - left]) * 8388608.0);
                const q: i32 = @intFromFloat(std.math.clamp(v, -8388608.0, 8388607.0));
                const at = 44 + f * 6 + ch * 3;
                const u: u32 = @bitCast(q);
                out[at] = @truncate(u);
                out[at + 1] = @truncate(u >> 8);
                out[at + 2] = @truncate(u >> 16);
            }
        }
    }
    return out;
}

fn writeHeader(h: *[44]u8, data_len: u32) void {
    @memcpy(h[0..4], "RIFF");
    std.mem.writeInt(u32, h[4..8], 36 + data_len, .little);
    @memcpy(h[8..16], "WAVEfmt ");
    std.mem.writeInt(u32, h[16..20], 16, .little);
    std.mem.writeInt(u16, h[20..22], 1, .little);
    std.mem.writeInt(u16, h[22..24], 2, .little);
    std.mem.writeInt(u32, h[24..28], RATE, .little);
    std.mem.writeInt(u32, h[28..32], RATE * 6, .little);
    std.mem.writeInt(u16, h[32..34], 6, .little);
    std.mem.writeInt(u16, h[34..36], 24, .little);
    @memcpy(h[36..40], "data");
    std.mem.writeInt(u32, h[40..44], data_len, .little);
}

// ── tests ──

const testing = std.testing;

test "acemusic output: silence keeps unit gain, a loud tone is brought to -16 LUFS and stays under full scale" {
    const a = testing.allocator;
    const silent = try a.alloc(f32, 2 * RATE);
    defer a.free(silent);
    @memset(silent, 0);
    try testing.expectEqual(@as(f64, 1.0), try trackGain(a, silent));
    // A 1 kHz full-scale tone, 2 s: K-weighting adds about +0.7 dB at 1 kHz, so the gain is well under 1.
    const tone = try a.alloc(f32, 2 * 2 * RATE);
    defer a.free(tone);
    for (0..2 * RATE) |i| {
        const v: f32 = @floatCast(@sin(2 * std.math.pi * 1000 * @as(f64, @floatFromInt(i)) / RATE));
        tone[2 * i] = v;
        tone[2 * i + 1] = v;
    }
    const g = try trackGain(a, tone);
    try testing.expect(g > 0.05 and g < 0.5);
    const wav = try listeningWav(a, tone);
    defer a.free(wav);
    try testing.expectEqualStrings("RIFF", wav[0..4]);
    try testing.expectEqual(@as(usize, 44 + 2 * RATE * 6), wav.len);
}

test "acemusic output: the soft clip passes quiet audio and bounds loud audio" {
    var x: [64]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = 0.1 * @as(f32, @floatCast(@sin(@as(f64, @floatFromInt(i)) * 0.05)));
    var xp: [rowLen(64)]f32 = undefined;
    var up: [4 * rowLen(64)]f32 = undefined;
    var out: [64]f32 = undefined;
    softClip(&x, &xp, &up, &out);
    // Away from the edges the oversampling round trip is transparent below the knee.
    for (16..48) |i| try testing.expectApproxEqAbs(x[i], out[i], 2e-3);
    for (&x) |*v| v.* *= 30;
    softClip(&x, &xp, &up, &out);
    for (out) |v| try testing.expect(@abs(v) <= 1);
}

test "acemusic output: the polyphase soft clip gives the direct scalar form's bits at every length" {
    const a = testing.allocator;
    var prng = std.Random.DefaultPrng.init(7);
    for ([_]usize{ 1, 7, 8, 9, 70, 300, 1001 }) |n| {
        const x = try a.alloc(f32, n);
        defer a.free(x);
        // Quiet, loud and over full scale, so the knee and the clip both act.
        for (x, 0..) |*v, i| v.* = (prng.random().float(f32) * 2 - 1) * @as(f32, if (i % 3 == 0) 0.3 else 1.6);
        const xp = try a.alloc(f32, rowLen(n));
        defer a.free(xp);
        const up = try a.alloc(f32, 4 * rowLen(n));
        defer a.free(up);
        const got = try a.alloc(f32, n);
        defer a.free(got);
        softClip(x, xp, up, got);
        const want = try a.alloc(f32, n);
        defer a.free(want);
        const up_ref = try a.alloc(f32, 4 * n);
        defer a.free(up_ref);
        directClip(x, up_ref, want);
        for (got, want) |g, w| try testing.expectEqual(w, g);
    }
}

/// The direct scalar form: each output sample walks its taps with bounds checks.
fn directClip(x: []const f32, up: []f32, out: []f32) void {
    const n = x.len;
    for (0..4 * n) |i| {
        var acc: f32 = 0;
        const top = i + HALF;
        var t: usize = top % 4;
        while (t < TAPS) : (t += 4) {
            if (t > top) break;
            const m = top - t;
            if (m >= 4 * n) continue;
            acc += (4 * FIR[t]) * x[m / 4];
        }
        up[i] = acc;
    }
    const threshold: f32 = @floatCast(std.math.pow(f64, 10, -0.01 / 20.0));
    const knee: f32 = @floatCast(std.math.pow(f64, 10, -2.0 / 20.0));
    const room = threshold - knee;
    for (up) |*v| {
        const mag = @abs(v.*);
        if (mag > knee) v.* = std.math.sign(v.*) * (threshold - room * @exp(-(mag - knee) / room));
    }
    for (0..n) |i| {
        var acc: f32 = 0;
        const top = 4 * i + HALF;
        for (0..TAPS) |t| {
            if (t > top) break;
            const m = top - t;
            if (m >= 4 * n) continue;
            acc += FIR[t] * up[m];
        }
        out[i] = std.math.clamp(acc, -1, 1);
    }
}
