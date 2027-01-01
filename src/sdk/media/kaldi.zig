const std = @import("std");

// ── Kaldi fbank (torchaudio.compliance.kaldi.fbank / kaldi-native-fbank) ──
// 16 kHz, 25 ms povey frames every 10 ms, snip_edges, no dither, DC removal,
// preemphasis 0.97, 512-point power spectrum, 80 mel bins 20 Hz–8 kHz, log.

const FRAME_LEN = 400;
const FRAME_SHIFT = 160;
const NFFT = 512;
pub const NUM_MELS = 80;

fn melScale(f: f64) f64 {
    return 1127.0 * @log(1.0 + f / 700.0);
}

/// Returns [frames * 80] row-major (caller frees). Empty when < 400 samples.
pub fn fbank(a: std.mem.Allocator, x: []const f32) ![]f32 {
    if (x.len < FRAME_LEN) return a.alloc(f32, 0);
    const frames = 1 + (x.len - FRAME_LEN) / FRAME_SHIFT;
    const out = try a.alloc(f32, frames * NUM_MELS);
    // Mel weights over bins 0..255 (Kaldi drops the Nyquist bin).
    var banks: [NUM_MELS][NFFT / 2]f64 = undefined;
    const mel_lo = melScale(20.0);
    const mel_hi = melScale(8000.0);
    const delta = (mel_hi - mel_lo) / @as(f64, NUM_MELS + 1);
    for (0..NUM_MELS) |b| {
        const left = mel_lo + @as(f64, @floatFromInt(b)) * delta;
        const center = left + delta;
        const right = center + delta;
        for (0..NFFT / 2) |i| {
            const mel = melScale(@as(f64, @floatFromInt(i)) * 16000.0 / NFFT);
            banks[b][i] = if (mel > left and mel < right)
                (if (mel <= center) (mel - left) / (center - left) else (right - mel) / (right - center))
            else
                0;
        }
    }
    var win: [FRAME_LEN]f64 = undefined;
    for (0..FRAME_LEN) |i| {
        const c = 0.5 - 0.5 * @cos(2.0 * std.math.pi * @as(f64, @floatFromInt(i)) / (FRAME_LEN - 1));
        win[i] = std.math.pow(f64, c, 0.85);
    }
    var re: [NFFT]f64 = undefined;
    var im: [NFFT]f64 = undefined;
    for (0..frames) |fi| {
        const seg = x[fi * FRAME_SHIFT ..][0..FRAME_LEN];
        var mean: f64 = 0;
        for (seg) |v| mean += v;
        mean /= FRAME_LEN;
        var buf: [FRAME_LEN]f64 = undefined;
        for (0..FRAME_LEN) |i| buf[i] = @as(f64, seg[i]) - mean;
        var i: usize = FRAME_LEN - 1;
        while (i > 0) : (i -= 1) buf[i] -= 0.97 * buf[i - 1];
        buf[0] -= 0.97 * buf[0];
        @memset(&re, 0);
        @memset(&im, 0);
        for (0..FRAME_LEN) |k| re[k] = buf[k] * win[k];
        fft(&re, &im);
        var power: [NFFT / 2]f64 = undefined;
        for (0..NFFT / 2) |k| power[k] = re[k] * re[k] + im[k] * im[k];
        for (0..NUM_MELS) |b| {
            var e: f64 = 0;
            for (0..NFFT / 2) |k| e += banks[b][k] * power[k];
            out[fi * NUM_MELS + b] = @floatCast(@log(@max(e, std.math.floatEps(f32))));
        }
    }
    return out;
}

/// In-place radix-2 complex FFT.
fn fft(re: *[NFFT]f64, im: *[NFFT]f64) void {
    var j: usize = 0;
    for (1..NFFT) |i| {
        var bit: usize = NFFT >> 1;
        while (j & bit != 0) : (bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            std.mem.swap(f64, &re[i], &re[j]);
            std.mem.swap(f64, &im[i], &im[j]);
        }
    }
    var len: usize = 2;
    while (len <= NFFT) : (len <<= 1) {
        const ang = -2.0 * std.math.pi / @as(f64, @floatFromInt(len));
        var i: usize = 0;
        while (i < NFFT) : (i += len) {
            for (0..len / 2) |k| {
                const wr = @cos(ang * @as(f64, @floatFromInt(k)));
                const wi = @sin(ang * @as(f64, @floatFromInt(k)));
                const ur = re[i + k];
                const ui = im[i + k];
                const vr = re[i + k + len / 2] * wr - im[i + k + len / 2] * wi;
                const vi = re[i + k + len / 2] * wi + im[i + k + len / 2] * wr;
                re[i + k] = ur + vr;
                im[i + k] = ui + vi;
                re[i + k + len / 2] = ur - vr;
                im[i + k + len / 2] = ui - vi;
            }
        }
    }
}
