//! What hears the words: WavLM, or Qwen3-ASR's audio encoder, which follows a voice through music. Either gives
//! [readings, 2 * width]: speech sounds, then tone, which the pack's own projection narrows.

const std = @import("std");
const config = @import("config.zig");
const ops = @import("../../mlx/ops.zig");
const Weights = @import("../../sdk/weights/resident.zig").Weights;
const QwenAudio = @import("../qwen3_asr/audio_tower.zig").QwenAudio;
const wavlm = @import("wavlm.zig");

const Array = ops.Array;
const Graph = ops.Graph;
const rate = @import("frontend.zig").sample_rate;
const get = wavlm.get;

/// How a set of ears reads audio, in samples.
pub const Reads = struct {
    /// Least audio a live chunk reads.
    context: usize,
    /// Longest audio heard at once.
    piece: usize,
    /// `rows` readings to every `grid` samples; the last `tail` give none.
    grid: usize,
    rows: usize,
    tail: usize = 0,
};

pub const Ears = union(config.Ears) {
    wavlm: wavlm.Wavlm,
    qwen: Qwen,

    pub fn init(a: std.mem.Allocator, kind: config.Ears, w: *const Weights, s: ops.Stream) !Ears {
        return switch (kind) {
            .wavlm => .{ .wavlm = try .init(a, w, s) },
            .qwen => .{ .qwen = try .init(a, w, s) },
        };
    }

    pub fn deinit(self: *Ears) void {
        switch (self.*) {
            inline else => |*e| e.deinit(),
        }
    }

    pub fn reads(self: *const Ears) Reads {
        return switch (self.*) {
            .wavlm => .{ .context = 3 * rate, .piece = 10 * rate, .grid = 320, .rows = 1, .tail = 80 },
            // A piece is the encoder's own attention window.
            .qwen => .{ .context = 5 * rate, .piece = 8 * rate, .grid = rate, .rows = 13 },
        };
    }

    /// First sample and length of what is read of `total` samples: from `first` on for a live chunk, else all of it.
    /// WavLM's readings stay on the clip's grid; Qwen's window is whole seconds that end with the newest sample.
    pub fn window(self: *const Ears, total: u64, first: ?u64, kept: u64) struct { i64, usize } {
        const context = self.reads().context;
        switch (self.*) {
            .wavlm => {
                var base: u64 = 0;
                if (first) |f| {
                    base = @min(total -| context, f -| rate / 4);
                    base = @max(base - base % 320, (kept + 319) / 320 * 320);
                }
                return .{ @intCast(base), @intCast(@max(total - base, 4000)) };
            },
            .qwen => {
                const span: usize = @intCast(total - (first orelse 0));
                const length = std.mem.alignForwardAnyAlign(usize, @max(span, context), rate);
                return .{ @as(i64, @intCast(total)) - @as(i64, @intCast(length)), length };
            },
        }
    }

    /// Where the middle of frame `frame` falls among the readings of a window from sample `base`.
    pub fn position(self: *const Ears, frame: u64, fps: u32, base: i64) f64 {
        const middle = @as(f64, @floatFromInt(frame)) + 0.5;
        const per_second: f64 = @floatFromInt(fps);
        switch (self.*) {
            .wavlm => return middle * (50.0 / per_second) - 0.5 - @as(f64, @floatFromInt(@divExact(base, 320))),
            .qwen => {
                // Thirteen readings a second, 80 ms apart from 5 ms on: the next second's first comes 40 ms after the last.
                const t = middle / per_second - @as(f64, @floatFromInt(base)) / rate - 0.005;
                const second = @floor(t);
                const into = t - second;
                return 13 * second + if (into < 0.96) into / 0.08 else 12 + (into - 0.96) / 0.04;
            },
        }
    }

    /// 16 kHz `pcm` to its readings. `floor` is the least standard deviation WavLM rescales to unit variance, else it
    /// blows silence up into speech; Qwen was trained at every loudness and hears a whisper as it is.
    pub fn encode(self: *Ears, g: *Graph, pcm: []const f32, floor: f32) !Array {
        return switch (self.*) {
            .wavlm => |*e| e.encode(g, pcm, floor),
            .qwen => |*e| e.encode(g, pcm),
        };
    }
};

/// The pack's projection of each half, standardized: [T, 2 * width] to [T, wavlm_dim] (not yet clipped).
pub fn project(g: *Graph, pack: *const Weights, features: Array) !Array {
    const h = @divExact(ops.shape(features)[1], 2);
    const ph = try g.matmul(try g.sub(try g.sliceAxis(features, 1, 0, h), try get(pack, "wavlm_pca.ph_mean")), try get(pack, "wavlm_pca.ph_basis"));
    const em = try g.matmul(try g.sub(try g.sliceAxis(features, 1, h, 2 * h), try get(pack, "wavlm_pca.em_mean")), try get(pack, "wavlm_pca.em_basis"));
    const both = try g.concat(&.{ ph, em }, 1);
    return g.div(try g.sub(both, try get(pack, "wavlm_pca.w_mean")), try get(pack, "wavlm_pca.w_std"));
}

/// Qwen3-ASR's audio encoder at its middle layer (speech sounds) and its last (tone).
const Qwen = struct {
    tower: QwenAudio,

    fn init(a: std.mem.Allocator, w: *const Weights, s: ops.Stream) !Qwen {
        const width: u32 = @intCast(ops.shape(try get(w, "audio_tower.conv_out.weight"))[0]);
        var layers: u32 = 0;
        var buf: [64]u8 = undefined;
        while (w.get(try std.fmt.bufPrint(&buf, "audio_tower.layers.{d}.fc1.weight", .{layers})) != null) layers += 1;
        if (layers < 2 or width < 64) return error.BadPackConfig;
        var self: Qwen = .{ .tower = try .init(a, .{ .d_model = width, .layers = layers, .heads = width / 64 }, w) };
        self.tower.s = s;
        return self;
    }

    fn deinit(self: *Qwen) void {
        self.tower.deinit();
    }

    fn encode(self: *Qwen, g: *Graph, pcm: []const f32) !Array {
        const layers = self.tower.cfg.layers;
        return g.adopt(try self.tower.heardAt(pcm, .{ layers / 2, layers }));
    }
};

// ── tests ──

const testing = std.testing;

test "stella ears: Qwen's window is whole seconds that end with the newest sample, and frames land on its readings" {
    const e: Ears = .{ .qwen = undefined };
    // A young session reads silence before its first sample.
    try testing.expectEqual(.{ @as(i64, 8000 - 80000), @as(usize, 80000) }, e.window(8000, 0, 0));
    try testing.expectEqual(.{ @as(i64, 160000 - 112000), @as(usize, 112000) }, e.window(160000, 160000 - 100000, 0));
    // The clip `[0, 5 s)`: frame 14 of 15 fps is centered 1.6 ms after reading 12 of the first second.
    const near = struct {
        fn near(want: f64, got: f64) !void {
            try testing.expectApproxEqAbs(want, got, 1e-9);
        }
    }.near;
    try near((0.5 / 15.0 - 0.005) / 0.08, e.position(0, 15, 0));
    try near(12 + (14.5 / 15.0 - 0.965) / 0.04, e.position(14, 15, 0));
    try near(13 + (15.5 / 15.0 - 1.005) / 0.08, e.position(15, 15, 0));
    try near(39 + (0.5 / 15.0 - 0.005) / 0.08, e.position(0, 15, -3 * rate));
}
