//! Polyphase Kaiser-windowed sinc resampling to 16 kHz. Filter parameters and boundary conditions are model-specific.
const std = @import("std");

// I0's power series converges rapidly over the Kaiser window's [0, beta].
fn besselZero(x: f64) f64 {
    var sum: f64 = 1;
    var term: f64 = 1;
    for (1..36) |k| {
        const scale = x / (2 * @as(f64, @floatFromInt(k)));
        term *= scale * scale;
        sum += term;
        if (term < 1e-16 * sum) break;
    }
    return sum;
}

pub const Kaiser = struct {
    beta: f64,
    cutoff: f64,
    width: f64,
    padding: enum { zero, edge },
    rounding: enum { nearest, ceil },
};

pub fn mono16k(a: std.mem.Allocator, x: []const f32, sr: u32, comptime filter: Kaiser) ![]f32 {
    if (sr == 0) return error.InvalidSampleRate;
    if (x.len == 0) return a.alloc(f32, 0);
    if (sr == 16000) return a.dupe(f32, x);
    const plan = try Plan.init(a, x.len, sr, filter);
    defer a.free(plan.taps);
    const out = try a.alloc(f32, plan.len);
    plan.render(x, 0, out);
    return out;
}

/// Each output slice keeps the full input and its absolute position, including taps across work boundaries.
pub const Plan = struct {
    taps: []f64,
    gain: f64,
    up: i64,
    down: i64,
    grid: i64,
    half: i64,
    zero_pad: bool,
    len: usize,

    pub fn init(a: std.mem.Allocator, input_len: usize, sr: u32, comptime filter: Kaiser) !Plan {
        if (sr == 0) return error.InvalidSampleRate;
        const gcd = std.math.gcd(sr, 16000);
        const up: i64 = 16000 / gcd;
        const down: i64 = sr / gcd;
        const rate = @max(up, down);
        const half: i64 = @intFromFloat(filter.width * @as(f64, @floatFromInt(rate)));
        // An unusual coprime rate cannot allocate an unbounded coefficient table.
        const grid = @min(rate, 8192);
        const count: usize = @intFromFloat(filter.width * @as(f64, @floatFromInt(grid)));
        const taps = try a.alloc(f64, count + 2);
        var norm: f64 = 0;
        for (taps[0 .. taps.len - 1], 0..) |*tap, i| {
            const d = @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(grid));
            const y = std.math.pi * filter.cutoff * d;
            const sinc = if (i == 0) 1 else @sin(y) / y;
            tap.* = sinc * besselZero(filter.beta * @sqrt(@max(0, 1 - d * d / (filter.width * filter.width))));
            norm += if (i == 0) tap.* else 2 * tap.*;
        }
        taps[taps.len - 1] = 0;
        const gain = @as(f64, @floatFromInt(up * grid)) / (@as(f64, @floatFromInt(rate)) * norm);
        const divisor: usize = @intCast(down);
        const rounding = if (filter.rounding == .ceil) divisor - 1 else divisor / 2;
        return .{
            .taps = taps,
            .gain = gain,
            .up = up,
            .down = down,
            .grid = grid,
            .half = half,
            .zero_pad = filter.padding == .zero,
            .len = (input_len * @as(usize, @intCast(up)) + rounding) / divisor,
        };
    }

    pub fn render(self: Plan, x: []const f32, first: usize, out: []f32) void {
        const up = self.up;
        const down = self.down;
        const rate = @max(up, down);
        const grid = self.grid;
        const half = self.half;
        const taps = self.taps;
        const last: i64 = @intCast(x.len - 1);
        for (out, first..) |*o, j| {
            const center = @as(i64, @intCast(j)) * down;
            var stop = @divFloor(center + half, up);
            var k = -@divFloor(half - center, up);
            if (self.zero_pad) {
                k = @max(0, k);
                stop = @min(last, stop);
            }
            var sum: f64 = 0;
            while (k <= stop) : (k += 1) {
                const pos = @abs(center - k * up) * @as(u64, @intCast(grid));
                const n = pos / @as(u64, @intCast(rate));
                const f = @as(f64, @floatFromInt(pos % @as(u64, @intCast(rate)))) / @as(f64, @floatFromInt(rate));
                const coeff = taps[n] + f * (taps[n + 1] - taps[n]);
                sum += coeff * x[@intCast(std.math.clamp(k, 0, last))];
            }
            o.* = @floatCast(sum * self.gain);
        }
    }
};
