//! ACE-Music-V1-Flash's audio decoder: latents [frames, 128] at 25 Hz to stereo 48 kHz PCM.
//!
//! Port of the reference `acemusic/backend/mlx/audio_decoder.py` (its MLX-convolution path): a 1-D bottleneck
//! (Snake, linear, Snake, linear, plus a linear shortcut) whose 8192 channels are read as 8 frequency bins of 1024
//! channels; one shared residual block; the channels split into the left and right streams, which share every later
//! weight; seven residual upsampling blocks (time x4, frequency x256 in all); a 7x7 convolution to the real and
//! imaginary parts of a 2048-bin spectrum, four spectrum frames per latent; then the inverse STFT (4096-point Hann
//! window, hop 480, `torch.istft(center=True)`).
//!
//! A residual block: the 1x1 projection of its input plus the transposed convolution's bias (both commute with
//! nearest upsampling, so they run at the input resolution and are added to every phase), plus Snake, a 3x3
//! convolution, the same Snake again, and the transposed convolution. Snake is `x + inverse_beta * sin(alpha * x)^2`,
//! per channel on the bottleneck and per frequency bin in the blocks.
//!
//! Numerics: weights and activations in the pack's FP16 (the reference default), Snake in f32 rounded once (its
//! kernel's float math), the spectrum in f32 from the output convolution on. Long inputs follow the reference
//! chunking: 128-frame chunks every 96 frames, the last end-aligned, each contributing its samples away from the
//! 16-frame overlap margins.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const resident = @import("../../sdk/weights/resident.zig");
const kernels = @import("kernels.zig");
const log = @import("../../sdk/util/log.zig");

const Graph = ops.Graph;
const Array = ops.Array;
const Dtype = ops.Dtype;
const Progress = @import("dit.zig").Dit.Progress;

pub const LATENT = 128;
pub const FFT_SIZE = 4096;
pub const HOP = 480;
pub const SAMPLES_PER_LATENT = 1920;
pub const BINS = FFT_SIZE / 2;
/// Spectrum frames per latent frame.
pub const SPEC_PER_LATENT = SAMPLES_PER_LATENT / HOP;

/// (time, frequency) strides of the seven upsampling blocks.
pub const STRIDES = [_][2]c_int{ .{ 2, 2 }, .{ 2, 2 }, .{ 1, 2 }, .{ 1, 2 }, .{ 1, 4 }, .{ 1, 2 }, .{ 1, 2 } };

/// `decoder/config.json`, checked against the geometry this port is written for.
pub const Config = struct {
    width: u32 = 128,
    latent_channels: u32 = LATENT,
    fft_size: u32 = FFT_SIZE,
    hop_size: u32 = HOP,
    samples_per_latent: u32 = SAMPLES_PER_LATENT,
    chunk_frames: u32 = 128,
    chunk_overlap: u32 = 32,

    pub fn parse(a: std.mem.Allocator, json: []const u8) !Config {
        const c = std.json.parseFromSliceLeaky(Config, a, json, .{ .ignore_unknown_fields = true }) catch return error.BadDecoderConfig;
        if (c.latent_channels != LATENT or c.fft_size != FFT_SIZE or c.hop_size != HOP or c.samples_per_latent != SAMPLES_PER_LATENT or
            c.width == 0 or c.chunk_frames == 0 or c.chunk_overlap >= c.chunk_frames or c.chunk_overlap % 2 != 0) return error.BadDecoderConfig;
        return c;
    }
};

pub const Decoder = struct {
    w: resident.Weights,
    cfg: Config,
    dtype: Dtype,
    s: mlx.mlx_stream,
    window: [FFT_SIZE]f32,
    /// Per block (pre_split, then the seven streams): the transposed convolution as per-phase ordinary convolutions.
    up: [1 + STRIDES.len]Upsample = undefined,
    up_len: usize = 0,
    /// The same blocks on the tensor convolutions (M5 and later, FP16), built in place of `up` and the flipped conv1.
    tensor: ?*Tensor = null,

    /// `dir` is the pack's `decoder/` folder; weights are cast to `dtype` and made resident.
    pub fn load(a: std.mem.Allocator, dir: []const u8, dtype: Dtype, s: mlx.mlx_stream) !Decoder {
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const io = std.Io.Threaded.global_single_threaded.io();
        const cfg_text = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(arena.allocator(), &.{ dir, "config.json" }), arena.allocator(), .limited(1 << 16));
        const cfg = try Config.parse(arena.allocator(), cfg_text);
        var w = try resident.loadWeightsFile(a, dir, "weights.safetensors");
        errdefer w.deinit();
        const tensor = dtype == .float16 and kernels.tensorAvailable(s);
        var it = w.map.iterator();
        while (it.next()) |e| {
            var c = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_astype(&c, e.value_ptr.*, dtype, s));
            try mlx.check(mlx.mlx_array_eval(c));
            _ = mlx.mlx_array_free(e.value_ptr.*);
            e.value_ptr.* = c;
        }
        // The blocks' 3x3 kernels are stored reversed in both spatial axes for `directConv` (the bottleneck's conv1 is
        // a linear layer and stays as it is).
        var flip_it = w.map.iterator();
        while (flip_it.next()) |e| if (!tensor and std.mem.endsWith(u8, e.key_ptr.*, ".conv1.weight") and ops.shape(e.value_ptr.*).len == 4) {
            var g = Graph.init(a, s);
            defer g.deinit();
            const flipped = try g.contiguous(try flipSpatial(&g, e.value_ptr.*));
            try ops.eval(flipped);
            _ = mlx.mlx_array_free(e.value_ptr.*);
            e.value_ptr.* = g.escape(flipped);
        };
        var d: Decoder = .{ .w = w, .cfg = cfg, .dtype = dtype, .s = s, .window = undefined };
        errdefer d.freeUpsample();
        for (&d.window, 0..) |*v, i| v.* = 0.5 - 0.5 * @cos(@as(f32, @floatFromInt(i)) * (2 * std.math.pi / @as(f32, FFT_SIZE)));
        try d.checkShapes();
        errdefer if (d.tensor) |t| t.deinit();
        if (tensor) {
            d.tensor = try Tensor.build(a, &d);
        } else {
            d.up[0] = try d.buildUpsample(a, "pre_split_block.transposed_conv.weight", .{}, .{ 1, 1 });
            d.up_len = 1;
            inline for (STRIDES, 0..) |st, i| {
                d.up[1 + i] = try d.buildUpsample(a, "decoder_stream.{d}.transposed_conv.weight", .{i}, st);
                d.up_len += 1;
            }
        }
        if (d.tensor != null) {
            // Every chunk has one shape: one silent chunk compiles each tensor kernel now, not in the first song.
            const silent = try a.alloc(f32, d.cfg.chunk_frames * LATENT);
            defer a.free(silent);
            @memset(silent, 0);
            a.free(try d.decode(a, silent, .{}));
        }
        return d;
    }

    pub fn deinit(d: *Decoder) void {
        d.freeUpsample();
        if (d.tensor) |t| t.deinit();
        d.w.deinit();
    }

    fn freeUpsample(d: *Decoder) void {
        for (d.up[0..d.up_len]) |*u| for (u.convs[0..u.n]) |c| {
            _ = mlx.mlx_array_free(c.w);
        };
        d.up_len = 0;
    }

    /// The reference's `_phase_convolutions`: for every (time group, frequency group) of phases sharing a padding,
    /// the taps each phase meets, gathered from the (out, kt, kf, in) kernel and stacked on the output axis.
    fn buildUpsample(d: *const Decoder, a: std.mem.Allocator, comptime name: []const u8, args: anytype, stride: [2]c_int) !Upsample {
        const w = try d.get(name, args);
        const k = ops.shape(w);
        var tg: [4]AxisGroup = undefined;
        var fg: [4]AxisGroup = undefined;
        const nt = try axisPhases(@intCast(k[1]), @intCast(stride[0]), &tg);
        const nf = try axisPhases(@intCast(k[2]), @intCast(stride[1]), &fg);
        var u: Upsample = .{};
        errdefer for (u.convs[0..u.n]) |c| {
            _ = mlx.mlx_array_free(c.w);
        };
        var g = Graph.init(a, d.s);
        defer g.deinit();
        for (tg[0..nt]) |t| for (fg[0..nf]) |f| {
            var parts: [16]Array = undefined;
            var np: usize = 0;
            for (0..t.n) |ti| for (0..f.n) |fi| {
                const ti_ids = try g.fromSlice(i32, t.taps[ti][0..t.count], &.{@intCast(t.count)});
                const fi_ids = try g.fromSlice(i32, f.taps[fi][0..f.count], &.{@intCast(f.count)});
                parts[np] = try g.take(try g.take(w, ti_ids, 1), fi_ids, 2);
                np += 1;
            };
            const kernel = try g.contiguous(try flipSpatial(&g, try g.concat(parts[0..np], 0)));
            try ops.eval(kernel);
            u.convs[u.n] = .{ .w = g.escape(kernel), .lo = .{ t.low, f.low }, .hi = .{ t.high, f.high }, .tp = t.phase, .nt = t.n, .fp = f.phase, .nf = f.n };
            u.n += 1;
        };
        return u;
    }

    fn get(d: *const Decoder, comptime fmt: []const u8, args: anytype) !Array {
        var buf: [96]u8 = undefined;
        return d.w.get(try std.fmt.bufPrint(&buf, fmt, args)) orelse error.MissingDecoderWeight;
    }

    fn checkShapes(d: *const Decoder) !void {
        const width: c_int = @intCast(d.cfg.width);
        const sh = ops.shape(try d.get("bottleneck_block.conv2.weight", .{}));
        if (sh.len != 2 or sh[0] != 64 * width or sh[1] != 64 * width) return error.BadDecoderWeights;
        const out = ops.shape(try d.get("output_conv.weight", .{}));
        if (out.len != 4 or out[0] != 2 or out[1] != 7 or out[2] != 7) return error.BadDecoderWeights;
        inline for (0..STRIDES.len) |i| {
            const t = ops.shape(try d.get("decoder_stream.{d}.transposed_conv.weight", .{i}));
            if (t.len != 4 or t[1] < STRIDES[i][0] or t[2] < STRIDES[i][1]) return error.BadDecoderWeights;
        }
    }

    /// Snake: per channel on a 3-D input, per frequency bin (axis -2) on a 4-D one; computed in f32, rounded once.
    fn snake(d: *const Decoder, parent: *Graph, x: Array, comptime name: []const u8, args: anytype) !Array {
        return snakeAt(parent, x, .{ try d.get(name ++ ".alpha", args), try d.get(name ++ ".inverse_beta", args) });
    }

    fn linearW(d: *const Decoder, g: *Graph, x: Array, comptime name: []const u8) !Array {
        return g.linear(x, try d.get(name ++ ".weight", .{}), try d.get(name ++ ".bias", .{}));
    }

    /// One residual upsampling block: [b, t, f, c] -> [b, t * st, f * sf, c'].
    fn block(d: *const Decoder, parent: *Graph, x_in: Array, comptime prefix: []const u8, args: anytype, stride: [2]c_int, up: usize) !Array {
        var g = parent.scope();
        defer g.deinit();
        const sh = ops.shape(x_in);
        const b = sh[0];
        const t = sh[1];
        const f = sh[2];
        const shortcut = try g.add(
            try g.linear(x_in, try d.get(prefix ++ ".projection.weight", args), try d.get(prefix ++ ".projection.bias", args)),
            try d.get(prefix ++ ".transposed_conv.bias", args),
        );
        var x = try d.snake(&g, x_in, prefix ++ ".act", args);
        x = try g.add(try directConv(&g, x, try d.get(prefix ++ ".conv1.weight", args), 1), try d.get(prefix ++ ".conv1.bias", args));
        x = try d.snake(&g, x, prefix ++ ".act", args);
        const c = ops.shape(shortcut)[3];
        // phases[tp][fp]: output phase (tp, fp) as [b, t, 1, f, 1, c].
        var phases: [4][4]Array = undefined;
        for (d.up[up].convs[0..d.up[up].n]) |pc| {
            const xp = try g.padAxis(try g.padAxis(x, 1, pc.lo[0], pc.hi[0]), 2, pc.lo[1], pc.hi[1]);
            const nt: c_int = @intCast(pc.nt);
            const nf: c_int = @intCast(pc.nf);
            const y = try g.reshape(try directConv(&g, xp, pc.w, 0), &.{ b, t, f, nt, nf, c });
            for (0..pc.nt) |ti| for (0..pc.nf) |fi| {
                const ti_c: c_int = @intCast(ti);
                const fi_c: c_int = @intCast(fi);
                const one = try g.slice(y, &.{ 0, 0, 0, ti_c, fi_c, 0 }, &.{ b, t, f, ti_c + 1, fi_c + 1, c });
                phases[pc.tp[ti]][pc.fp[fi]] = try g.reshape(one, &.{ b, t, 1, f, 1, c });
            };
        }
        var rows: [4]Array = undefined;
        for (0..@intCast(stride[0])) |tp| rows[tp] = try g.concat(phases[tp][0..@intCast(stride[1])], 4);
        const y = try g.concat(rows[0..@intCast(stride[0])], 2); // [b, t, st, f, sf, c]
        const sum = try g.add(y, try g.reshape(shortcut, &.{ b, t, 1, f, 1, c }));
        return parent.keep(try g.reshape(sum, &.{ b, t * stride[0], f * stride[1], c }));
    }

    /// [n, frames, 128] -> the spectrum [n * 2, 4 * frames, 2048, 2] in f32 (the n left rows first).
    pub fn spectrum(d: *const Decoder, parent: *Graph, latent: Array) !Array {
        var g = parent.scope();
        defer g.deinit();
        const sh = ops.shape(latent);
        const n = sh[0];
        const frames = sh[1];
        const width: c_int = @intCast(d.cfg.width);
        const lat = try g.astype(latent, d.dtype);
        var x = try d.linearW(&g, try d.snake(&g, lat, "bottleneck_block.act", .{}), "bottleneck_block.conv1");
        x = try g.add(
            try d.linearW(&g, try d.snake(&g, x, "bottleneck_block.act2", .{}), "bottleneck_block.conv2"),
            try d.linearW(&g, lat, "bottleneck_block.shortcut"),
        );
        // The channels are (8 * width) groups of 8 frequency bins.
        x = try g.transpose(try g.reshape(x, &.{ n, frames, 8 * width, 8 }), &.{ 0, 1, 3, 2 });
        if (d.tensor) |t| return parent.keep(try g.astype(try t.spectrum(&g, x), .float32));
        x = try d.block(&g, x, "pre_split_block", .{}, .{ 1, 1 }, 0);
        try ops.eval(x);
        // The two halves of the channels are the left and right streams.
        const half = @divExact(ops.shape(x)[3], 2);
        x = try g.concat(&.{ try g.sliceAxis(x, 3, 0, half), try g.sliceAxis(x, 3, half, 2 * half) }, 0);
        inline for (STRIDES, 0..) |st, i| {
            var c = g.scope();
            defer c.deinit();
            const y = try d.block(&c, x, "decoder_stream.{d}", .{i}, st, 1 + i);
            try ops.eval(y);
            x = try g.keep(y);
        }
        const out = try g.add(try g.conv2d(x, try d.get("output_conv.weight", .{}), 1, 3, 1, 1), try d.get("output_conv.bias", .{}));
        return parent.keep(try g.astype(out, .float32));
    }

    /// One batch of chunks [n, frames, 128] -> stereo [n][2][frames * 1920] samples (caller frees).
    fn decodeChunks(d: *const Decoder, a: std.mem.Allocator, latent: Array) ![]f32 {
        var g = Graph.init(a, d.s);
        defer g.deinit();
        const sh = ops.shape(latent);
        const n: usize = @intCast(sh[0]);
        const frames: usize = @intCast(sh[1]);
        const spec = try d.spectrum(&g, latent);
        const rows = n * 2;
        const spec_frames = frames * SPEC_PER_LATENT;
        const re = try g.reshape(try g.sliceAxis(spec, 3, 0, 1), &.{ @intCast(rows), @intCast(spec_frames), BINS });
        const im = try g.reshape(try g.sliceAxis(spec, 3, 1, 2), &.{ @intCast(rows), @intCast(spec_frames), BINS });
        const unit = try g.adopt(mlx.mlx_array_new_complex(0, 1));
        // The model does not predict the Nyquist bin: it is zero.
        const bins = try g.padAxis(try g.add(re, try g.mul(im, unit)), 2, 0, 1);
        const sig = try g.contiguous(try g.call(mlx.mlx_fft_irfft, .{ bins, FFT_SIZE, -1, mlx.MLX_FFT_NORM_BACKWARD }));
        const samples = frames * SAMPLES_PER_LATENT;
        const out = try a.alloc(f32, rows * samples);
        errdefer a.free(out);
        try ops.eval(sig);
        const data = (mlx.mlx_array_data_float32(sig) orelse return error.NoData)[0 .. rows * spec_frames * FFT_SIZE];
        // Row r is stream (r / n) of chunk (r % n); the output is chunk-major.
        for (0..rows) |r| {
            const chunk = r % n;
            const ch = r / n;
            overlapAdd(data[r * spec_frames * FFT_SIZE ..][0 .. spec_frames * FFT_SIZE], spec_frames, &d.window, out[(chunk * 2 + ch) * samples ..][0..samples]);
        }
        return out;
    }

    /// The whole decode: latents [total, 128] (f32, frame-major) -> interleaved stereo f32 [total * 1920 * 2].
    /// `progress` is called after each chunk; an error stops the decode.
    pub fn decode(d: *const Decoder, a: std.mem.Allocator, latent: []const f32, progress: Progress) ![]f32 {
        const total = latent.len / LATENT;
        const chunk: usize = d.cfg.chunk_frames;
        const hop = chunk - d.cfg.chunk_overlap;
        const margin: usize = (d.cfg.chunk_overlap / 2) * SAMPLES_PER_LATENT;
        var starts: std.ArrayList(usize) = .empty;
        defer starts.deinit(a);
        if (total >= chunk) {
            var s: usize = 0;
            while (s + chunk <= total) : (s += hop) try starts.append(a, s);
        }
        if (starts.items.len == 0 or starts.items[starts.items.len - 1] + chunk != total)
            try starts.append(a, if (total > chunk) total - chunk else 0);
        const out = try a.alloc(f32, total * SAMPLES_PER_LATENT * 2);
        errdefer a.free(out);
        var position: usize = 0;
        for (starts.items, 0..) |start, idx| {
            const last = idx + 1 == starts.items.len;
            const frames = @min(chunk, total - start);
            var group_end = (start + frames) * SAMPLES_PER_LATENT;
            if (!last) group_end -= margin;
            if (group_end <= position) continue;
            var g = Graph.init(a, d.s);
            defer g.deinit();
            const lat = try g.fromSlice(f32, latent[start * LATENT ..][0 .. frames * LATENT], &.{ 1, @intCast(frames), LATENT });
            const audio = try d.decodeChunks(a, lat);
            defer a.free(audio);
            const n_samples = frames * SAMPLES_PER_LATENT;
            const end = n_samples - (if (last) 0 else margin);
            const abs_end = start * SAMPLES_PER_LATENT + end;
            if (abs_end <= position) continue;
            var i = position - start * SAMPLES_PER_LATENT;
            while (i < end) : (i += 1) {
                const o = start * SAMPLES_PER_LATENT + i;
                out[o * 2] = audio[i];
                out[o * 2 + 1] = audio[n_samples + i];
            }
            position = abs_end;
            if (progress.step) |f| try f(progress.ctx, @intCast(idx + 1), @intCast(starts.items.len));
        }
        return out;
    }
};

/// Snake on its last-but-one axis of a 4-D input (one factor per frequency bin), or per channel on a 3-D one: f32
/// math rounded once to the input's dtype.
fn snakeAt(parent: *Graph, x: Array, factors: [2]Array) !Array {
    var g = parent.scope();
    defer g.deinit();
    var alpha = try g.astype(factors[0], .float32);
    var inv_beta = try g.astype(factors[1], .float32);
    if (ops.shape(x).len == 4) {
        const bins = ops.shape(alpha)[0];
        alpha = try g.reshape(alpha, &.{ bins, 1 });
        inv_beta = try g.reshape(inv_beta, &.{ bins, 1 });
    }
    const xf = try g.astype(x, .float32);
    const wave = try g.sin(try g.mul(xf, alpha));
    return parent.keep(try g.astype(try g.add(xf, try g.mul(try g.mul(inv_beta, wave), wave)), ops.dtype(x)));
}

const Pair = struct { y: Array, z: ?Array = null };

/// One convolution on the tensor kernel: its weight as the implicit GEMM's right matrix [taps * in, out].
const TConv = struct {
    w: Array,
    bias: Array,
    c: kernels.Wide,

    fn apply(c: *const TConv, t: *const Tensor, g: *Graph, x: Array, e: kernels.Epilogue) !Pair {
        if (try kernels.wide(x, c.w, c.bias, t.zeros, c.c, e, g.s)) |r| return .{ .y = try g.adopt(r.y), .z = if (r.z) |z| try g.adopt(z) else null };
        return c.plain(g, x, e);
    }

    /// The same result from MLX's own operations, for shapes the kernel does not take (the reference's `_plain`).
    fn plain(c: *const TConv, g: *Graph, x: Array, e: kernels.Epilogue) !Pair {
        const geo = c.c;
        const gout = @divExact(geo.out, geo.groups);
        var parts: [2]Array = undefined;
        for (0..@intCast(geo.groups)) |i| {
            const lo: c_int = @intCast(i);
            const wi = try g.transpose(try g.reshape(try g.sliceAxis(c.w, 1, lo * gout, (lo + 1) * gout), &.{ geo.kh, geo.kw, geo.channels, gout }), &.{ 3, 0, 1, 2 });
            const xp = try g.padAxis(try g.padAxis(x, 1, geo.low_h, geo.kh - 1 - geo.low_h), 2, geo.low_w[i], geo.kw - 1 - geo.low_w[i]);
            parts[i] = try directConv(g, xp, try flipSpatial(g, wi), 0);
        }
        var y = try g.add(if (geo.groups == 1) parts[0] else try g.concat(parts[0..2], 3), c.bias);
        const sh = ops.shape(y);
        var sc_channels = geo.out;
        if (e.shortcut) |sc| {
            sc_channels = ops.shape(sc)[3];
            var copies: [16]Array = undefined;
            const phases: usize = @intCast(@divExact(geo.out, sc_channels));
            for (copies[0..phases]) |*cp| cp.* = sc;
            y = try g.add(y, try g.concat(copies[0..phases], 3));
        }
        if (e.snake) |f| y = try snakeAt(g, y, f);
        const z = if (e.snake_next) |f|
            try g.reshape(try snakeAt(g, try g.reshape(y, &.{ sh[0], sh[1], -1, sc_channels }), f), sh)
        else
            null;
        return .{ .y = y, .z = z };
    }
};

/// Output phases a per-phase convolution writes: [tp][fp] of its [b, t, f, nt, nf, c] result.
const PhaseMap = struct { tp: [4]u8, nt: usize, fp: [4]u8, nf: usize };

const TBlock = struct {
    /// The 1x1 shortcut projection, the transposed convolution's bias folded into its own.
    projection: TConv,
    /// conv1, stored with its bias and the block's Snake applied.
    conv1: TConv,
    /// The transposed convolution: one merged kernel writing every phase interleaved (time stride 1), else one
    /// convolution per phase group.
    up: [4]TConv = undefined,
    phases: [4]PhaseMap = undefined,
    n_up: usize = 0,
    merged: bool,
    stride: [2]c_int,
    /// This block's Snake (alpha, inverse_beta), borrowed from the weight map.
    snake: [2]Array,
};

/// The decoder's blocks and output layer on the tensor kernels (the reference's `_tensor_spectrum`).
pub const Tensor = struct {
    a: std.mem.Allocator,
    blocks: [1 + STRIDES.len]TBlock = undefined,
    out_w: Array = .{},
    out_b: Array = .{},
    /// f16 zeros a tap outside the image reads, at least the widest input plus a tile.
    zeros: Array = .{},
    own: std.ArrayList(Array) = .empty,

    fn build(a: std.mem.Allocator, d: *Decoder) !*Tensor {
        const t = try a.create(Tensor);
        t.* = .{ .a = a };
        errdefer t.deinit();
        var g = Graph.init(a, d.s);
        defer g.deinit();
        t.zeros = try t.keep(&g, try g.zeros(&.{4096 + 32}, .float16));
        t.blocks[0] = try t.block(&g, d, "pre_split_block", .{}, .{ 1, 1 });
        inline for (STRIDES, 0..) |st, i| t.blocks[1 + i] = try t.block(&g, d, "decoder_stream.{d}", .{i}, st);
        t.out_w = try d.get("output_conv.weight", .{});
        t.out_b = try d.get("output_conv.bias", .{});
        log.info("[acemusic] decoder on the tensor convolutions\n", .{});
        return t;
    }

    fn deinit(t: *Tensor) void {
        for (t.own.items) |x| _ = mlx.mlx_array_free(x);
        t.own.deinit(t.a);
        t.a.destroy(t);
    }

    fn keep(t: *Tensor, g: *Graph, x: Array) !Array {
        const c = try g.contiguous(x);
        try ops.eval(c);
        const out = g.escape(c);
        errdefer _ = mlx.mlx_array_free(out);
        try t.own.append(t.a, out);
        return out;
    }

    /// `parts` (kernel [gout, kh, kw, in] each, with its low padding) concatenated on the output axis.
    fn conv(t: *Tensor, g: *Graph, parts: []const Array, lows: []const [2]c_int, bias: ?Array) !TConv {
        const ks = ops.shape(parts[0]);
        var cols: [2]Array = undefined;
        for (parts, 0..) |p, i| {
            if (lows[i][0] != lows[0][0]) return error.BadDecoderWeights;
            cols[i] = try g.reshape(try g.transpose(p, &.{ 1, 2, 3, 0 }), &.{ -1, ks[0] });
        }
        const out = ks[0] * @as(c_int, @intCast(parts.len));
        const w = if (parts.len == 1) cols[0] else try g.concat(cols[0..parts.len], 1);
        const b = bias orelse try g.zeros(&.{out}, .float16);
        return .{
            .w = try t.keep(g, try g.astype(w, .float16)),
            .bias = try t.keep(g, try g.astype(b, .float16)),
            .c = .{ .out = out, .groups = @intCast(parts.len), .channels = ks[3], .kh = ks[1], .kw = ks[2], .low_h = lows[0][0], .low_w = .{ lows[0][1], lows[parts.len - 1][1] } },
        };
    }

    fn block(t: *Tensor, parent: *Graph, d: *Decoder, comptime prefix: []const u8, args: anytype, stride: [2]c_int) !TBlock {
        var g = parent.scope();
        defer g.deinit();
        const pw = try d.get(prefix ++ ".projection.weight", args);
        const pb = try g.add(try d.get(prefix ++ ".projection.bias", args), try d.get(prefix ++ ".transposed_conv.bias", args));
        var b: TBlock = .{
            .projection = try t.conv(&g, &.{try g.expandDims(try g.expandDims(pw, 1), 1)}, &.{.{ 0, 0 }}, pb),
            .conv1 = try t.conv(&g, &.{try d.get(prefix ++ ".conv1.weight", args)}, &.{.{ 1, 1 }}, try d.get(prefix ++ ".conv1.bias", args)),
            .merged = stride[0] == 1,
            .stride = stride,
            .snake = .{ try d.get(prefix ++ ".act.alpha", args), try d.get(prefix ++ ".act.inverse_beta", args) },
        };
        const w = try d.get(prefix ++ ".transposed_conv.weight", args);
        const k = ops.shape(w);
        var tg: [4]AxisGroup = undefined;
        var fg: [4]AxisGroup = undefined;
        const nt = try axisPhases(@intCast(k[1]), @intCast(stride[0]), &tg);
        const nf = try axisPhases(@intCast(k[2]), @intCast(stride[1]), &fg);
        // The kernels (out, kt, kf, in) one group of phases meets, stacked on the output axis in phase order.
        const Kern = struct {
            fn of(c: *Graph, src: Array, tgrp: AxisGroup, fgrp: AxisGroup) !Array {
                var parts: [16]Array = undefined;
                var np: usize = 0;
                for (0..tgrp.n) |ti| for (0..fgrp.n) |fi| {
                    const ti_ids = try c.fromSlice(i32, tgrp.taps[ti][0..tgrp.count], &.{@intCast(tgrp.count)});
                    const fi_ids = try c.fromSlice(i32, fgrp.taps[fi][0..fgrp.count], &.{@intCast(fgrp.count)});
                    parts[np] = try c.take(try c.take(src, ti_ids, 1), fi_ids, 2);
                    np += 1;
                };
                return c.concat(parts[0..np], 0);
            }
        };
        if (b.merged) {
            // One kernel: its channel order must be the interleaved phase order, in groups of equal width.
            if (nt != 1 or nf > 2) return error.BadDecoderWeights;
            var parts: [2]Array = undefined;
            var lows: [2][2]c_int = undefined;
            var next: u8 = 0;
            for (fg[0..nf], 0..) |f, j| {
                if (f.n != fg[0].n) return error.BadDecoderWeights;
                for (f.phase[0..f.n]) |p| {
                    if (p != next) return error.BadDecoderWeights;
                    next += 1;
                }
                parts[j] = try Kern.of(&g, w, tg[0], f);
                lows[j] = .{ tg[0].low, f.low };
            }
            b.up[0] = try t.conv(&g, parts[0..nf], lows[0..nf], null);
            b.n_up = 1;
        } else {
            for (tg[0..nt]) |tgrp| for (fg[0..nf]) |fgrp| {
                b.up[b.n_up] = try t.conv(&g, &.{try Kern.of(&g, w, tgrp, fgrp)}, &.{.{ tgrp.low, fgrp.low }}, null);
                b.phases[b.n_up] = .{ .tp = tgrp.phase, .nt = tgrp.n, .fp = fgrp.phase, .nf = fgrp.n };
                b.n_up += 1;
            };
        }
        // The tensor copies replace the originals.
        var buf: [96]u8 = undefined;
        inline for (.{ ".projection.weight", ".conv1.weight", ".transposed_conv.weight" }) |leaf| d.w.remove(try std.fmt.bufPrint(&buf, prefix ++ leaf, args));
        return b;
    }

    /// One residual block: the output and, from a merged kernel with a next block, its input after that block's
    /// Snake. `activated`: `x` after this block's Snake, when the previous block computed it.
    fn run(t: *const Tensor, g: *Graph, x: Array, activated: ?Array, index: usize) !Pair {
        const b = &t.blocks[index];
        const sh = ops.shape(x);
        const shortcut = (try b.projection.apply(t, g, x, .{})).y;
        const act = activated orelse try snakeAt(g, x, b.snake);
        const h = (try b.conv1.apply(t, g, act, .{ .snake = b.snake })).y;
        const c = ops.shape(shortcut)[3];
        if (b.merged) {
            const next: ?[2]Array = if (index + 1 < t.blocks.len) t.blocks[index + 1].snake else null;
            const r = try b.up[0].apply(t, g, h, .{ .shortcut = shortcut, .snake_next = next });
            const shape = [_]c_int{ sh[0], sh[1], sh[2] * b.stride[1], c };
            return .{ .y = try g.reshape(r.y, &shape), .z = if (r.z) |z| try g.reshape(z, &shape) else null };
        }
        var phases: [4][4]Array = undefined;
        for (b.up[0..b.n_up], b.phases[0..b.n_up]) |*u, pm| {
            const nt: c_int = @intCast(pm.nt);
            const nf: c_int = @intCast(pm.nf);
            const y = try g.reshape((try u.apply(t, g, h, .{})).y, &.{ sh[0], sh[1], sh[2], nt, nf, c });
            for (0..pm.nt) |ti| for (0..pm.nf) |fi| {
                const ti_c: c_int = @intCast(ti);
                const fi_c: c_int = @intCast(fi);
                const one = try g.slice(y, &.{ 0, 0, 0, ti_c, fi_c, 0 }, &.{ sh[0], sh[1], sh[2], ti_c + 1, fi_c + 1, c });
                phases[pm.tp[ti]][pm.fp[fi]] = try g.reshape(one, &.{ sh[0], sh[1], 1, sh[2], 1, c });
            };
        }
        var rows: [4]Array = undefined;
        for (0..@intCast(b.stride[0])) |tp| rows[tp] = try g.concat(phases[tp][0..@intCast(b.stride[1])], 4);
        const y = try g.add(try g.concat(rows[0..@intCast(b.stride[0])], 2), try g.reshape(shortcut, &.{ sh[0], sh[1], 1, sh[2], 1, c }));
        return .{ .y = try g.reshape(y, &.{ sh[0], sh[1] * b.stride[0], sh[2] * b.stride[1], c }) };
    }

    /// The blocks from the bottleneck's [n, frames, 8, channels] to the f16 spectrum [2n, 4 frames, 2048, 2].
    fn spectrum(t: *const Tensor, parent: *Graph, x_in: Array) !Array {
        var g = parent.scope();
        defer g.deinit();
        const first = try t.run(&g, x_in, null, 0);
        try ops.asyncMany(&.{ first.y, first.z.? });
        // The two halves of the channels are the left and right streams; they share every later weight.
        const half = @divExact(ops.shape(first.y)[3], 2);
        const stereo = try g.concat(&.{ try g.sliceAxis(first.y, 3, 0, half), try g.sliceAxis(first.y, 3, half, 2 * half) }, 0);
        const act = try g.concat(&.{ try g.sliceAxis(first.z.?, 3, 0, half), try g.sliceAxis(first.z.?, 3, half, 2 * half) }, 0);
        const x = try t.runRange(&g, stereo, act, 1, 3);
        const h = ops.shape(x)[1];
        // Process one channel at a time on the tensor path. The MLX fallback
        // needs smaller time tiles, also non-power-of-two to preserve its numerics.
        if (std.math.isPowerOfTwo(h)) {
            if (ops.shape(x)[0] != 2) return t.tail(parent, x);
            const left = try t.tail(&g, try g.sliceAxis(x, 0, 0, 1));
            try ops.eval(left);
            const right = try t.tail(&g, try g.sliceAxis(x, 0, 1, 2));
            return parent.concat(&.{ left, right }, 0);
        }
        const tile: c_int = 96;
        if (h <= tile) return t.tail(parent, x);
        // After both time upsamplers each block preserves time. Include the
        // 7x7 output layer and both convolutions of each remaining block.
        var halo: c_int = 3;
        for (t.blocks[3..]) |b| {
            const up = b.up[0].c;
            halo += 1 + @max(up.low_h, up.kh - 1 - up.low_h);
        }
        if (2 * halo >= tile) return t.tail(parent, x);
        var parts: std.ArrayList(Array) = .empty;
        defer parts.deinit(g.a);
        var pos: c_int = 0;
        while (pos < h) {
            var c = g.scope();
            defer c.deinit();
            const start = std.math.clamp(pos - halo, 0, h - tile);
            const end = if (start + tile == h) h else start + tile - halo;
            const out = try t.tail(&c, try c.sliceAxis(x, 1, start, start + tile));
            try ops.eval(out);
            try parts.append(g.a, try g.sliceAxis(out, 1, pos - start, end - start));
            pos = end;
        }
        return parent.concat(parts.items, 1);
    }

    fn runRange(t: *const Tensor, g: *Graph, input: Array, activated: ?Array, start: usize, end: usize) !Array {
        var x = input;
        var act = activated;
        for (start..end) |i| {
            var c = g.scope();
            defer c.deinit();
            const r = try t.run(&c, x, act, i);
            g.drop(x);
            if (act) |z| g.drop(z);
            if (r.z) |z| try ops.asyncMany(&.{ r.y, z }) else try ops.asyncMany(&.{r.y});
            x = try g.keep(r.y);
            act = if (r.z) |z| try g.keep(z) else null;
        }
        return x;
    }

    fn tail(t: *const Tensor, parent: *Graph, input: Array) !Array {
        var g = parent.scope();
        defer g.deinit();
        const x = try t.runRange(&g, try g.keep(input), null, 3, t.blocks.len);
        if (try kernels.narrow(x, t.out_w, t.out_b, t.zeros, .{ 3, 3 }, g.s)) |y| return parent.keep(try g.adopt(y));
        return parent.keep(try g.add(try g.conv2d(x, t.out_w, 1, 3, 1, 1), t.out_b));
    }
};

/// A stride-1 2-D convolution that never takes MLX's Winograd path: the reference decodes with
/// `MLX_CONV_WINOGRAD=0` (direct convolutions), and Winograd moves the FP32 decode off it. The flag is
/// process-wide, so here the kernel is stored reversed in both spatial axes (`flipSpatial`) and the convolution
/// flips it back, a form the Winograd path does not take.
fn directConv(g: *Graph, x: Array, flipped: Array, pad: c_int) !Array {
    const one = [2]c_int{ 1, 1 };
    const p = [2]c_int{ pad, pad };
    return g.call(mlx.mlx_conv_general, .{ x, flipped, &one, @as(usize, 2), &p, @as(usize, 2), &p, @as(usize, 2), &one, @as(usize, 2), &one, @as(usize, 2), @as(c_int, 1), true });
}

/// [o, kh, kw, i] with both spatial axes reversed.
fn flipSpatial(g: *Graph, w: Array) !Array {
    var out = w;
    inline for (.{ 1, 2 }) |axis| {
        const k: usize = @intCast(ops.shape(w)[axis]);
        var rev: [16]i32 = undefined;
        if (k > rev.len) return error.BadDecoderWeights;
        for (0..k) |i| rev[i] = @intCast(k - 1 - i);
        out = try g.take(out, try g.fromSlice(i32, rev[0..k], &.{@intCast(k)}), axis);
    }
    return out;
}

/// One ordinary convolution standing for a group of transposed-convolution phases.
const PhaseConv = struct {
    w: Array,
    lo: [2]c_int,
    hi: [2]c_int,
    tp: [4]u8,
    nt: usize,
    fp: [4]u8,
    nf: usize,
};

const Upsample = struct {
    convs: [4]PhaseConv = undefined,
    n: usize = 0,
};

/// Phases along one axis that share a padding: `taps[i]` (in correlation order) for output phase `phase[i]`.
pub const AxisGroup = struct {
    low: c_int,
    high: c_int,
    count: usize,
    n: usize = 0,
    phase: [4]u8 = undefined,
    taps: [4][4]i32 = undefined,
};

/// The reference's `_phases`: a transposed convolution with `kernel` taps, stride `stride` and padding
/// `(kernel - stride) / 2` along one axis, split by output phase into ordinary convolutions of `kernel / stride` taps.
pub fn axisPhases(kernel: usize, stride: usize, out: *[4]AxisGroup) !usize {
    if (stride == 0 or stride > 4 or kernel < stride or kernel % stride != 0 or kernel / stride > 4) return error.BadDecoderWeights;
    const padding = (kernel - stride) / 2;
    const count = kernel / stride;
    var len: usize = 0;
    for (0..stride) |phase| {
        const shift = (phase + padding) / stride;
        const first = (phase + padding) % stride;
        if (shift > count - 1) return error.BadDecoderWeights;
        const low: c_int = @intCast(count - 1 - shift);
        const high: c_int = @intCast(shift);
        var gi: usize = 0;
        while (gi < len and !(out[gi].low == low and out[gi].high == high)) gi += 1;
        if (gi == len) {
            out[len] = .{ .low = low, .high = high, .count = count };
            len += 1;
        }
        const grp = &out[gi];
        grp.phase[grp.n] = @intCast(phase);
        for (0..count) |idx| grp.taps[grp.n][idx] = @intCast(stride * (count - 1 - idx) + first);
        grp.n += 1;
    }
    return len;
}

/// `torch.istft(center=True)` on one stream: each output sample is the window-weighted sum of the irfft frames that
/// cover it (frame order, as the reference kernel loops) divided by the summed squared window; sample 0 sits
/// FFT_SIZE / 2 into the first frame and the output is `out.len` samples long.
pub fn overlapAdd(frames_data: []const f32, frames: usize, window: *const [FFT_SIZE]f32, out: []f32) void {
    for (out, 0..) |*o, idx| {
        const sample = idx + FFT_SIZE / 2;
        const first = if (sample + HOP >= FFT_SIZE) (sample + HOP - FFT_SIZE) / HOP else 0;
        const last = @min(frames - 1, sample / HOP);
        var signal: f32 = 0;
        var norm: f32 = 0;
        var f = first;
        while (f <= last) : (f += 1) {
            const off = sample - f * HOP;
            const w = window[off];
            signal += frames_data[f * FFT_SIZE + off] * w;
            norm += w * w;
        }
        o.* = signal / norm;
    }
}

// ── tests ──

const testing = std.testing;
const oracle = @import("oracle.zig");
const fixture = @import("../../sdk/testing/fixture.zig");

test "acemusic decoder: the config is checked against the geometry the port is written for" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c = try Config.parse(a, "{\"width\": 128, \"latent_channels\": 128, \"fft_size\": 4096, \"hop_size\": 480, \"samples_per_latent\": 1920, \"chunk_frames\": 128, \"chunk_overlap\": 32}");
    try testing.expectEqual(@as(u32, 96), c.chunk_frames - c.chunk_overlap);
    try testing.expectError(error.BadDecoderConfig, Config.parse(a, "{\"hop_size\": 512}"));
    try testing.expectError(error.BadDecoderConfig, Config.parse(a, "{\"chunk_overlap\": 128}"));
    try testing.expectError(error.BadDecoderConfig, Config.parse(a, "{"));
}

test "acemusic decoder: transposed-convolution phases match the reference's split" {
    var gs: [4]AxisGroup = undefined;
    // kernel 4, stride 2, padding 1: phase 0 taps [3, 1] padded (1, 0); phase 1 taps [2, 0] padded (0, 1).
    try testing.expectEqual(@as(usize, 2), try axisPhases(4, 2, &gs));
    try testing.expectEqual(@as(c_int, 1), gs[0].low);
    try testing.expectEqualSlices(i32, &.{ 3, 1 }, gs[0].taps[0][0..2]);
    try testing.expectEqualSlices(i32, &.{ 2, 0 }, gs[1].taps[0][0..2]);
    // kernel 8, stride 4, padding 2: phases 0, 1 padded (1, 0); phases 2, 3 padded (0, 1).
    try testing.expectEqual(@as(usize, 2), try axisPhases(8, 4, &gs));
    try testing.expectEqualSlices(u8, &.{ 0, 1 }, gs[0].phase[0..2]);
    try testing.expectEqualSlices(i32, &.{ 6, 2 }, gs[0].taps[0][0..2]);
    try testing.expectEqualSlices(i32, &.{ 7, 3 }, gs[0].taps[1][0..2]);
    try testing.expectEqualSlices(i32, &.{ 5, 1 }, gs[1].taps[1][0..2]);
    try testing.expectEqual(@as(c_int, 1), gs[1].high);
    // kernel 3, stride 1: one flipped convolution, padding (1, 1).
    try testing.expectEqual(@as(usize, 1), try axisPhases(3, 1, &gs));
    try testing.expectEqualSlices(i32, &.{ 2, 1, 0 }, gs[0].taps[0][0..3]);
    try testing.expectEqual(@as(c_int, 1), gs[0].low);
    try testing.expectEqual(@as(c_int, 1), gs[0].high);
}

test "acemusic decoder: overlap-add of windowed frames gives the signal back, centred like torch.istft" {
    var w: [FFT_SIZE]f32 = undefined;
    for (&w, 0..) |*v, i| v.* = 0.5 - 0.5 * @cos(@as(f32, @floatFromInt(i)) * (2 * std.math.pi / @as(f32, FFT_SIZE)));
    const spec_frames = 12;
    const n_out = spec_frames * HOP;
    // The centred signal x; frame f covers x[f * HOP - FFT_SIZE / 2 ..][0..FFT_SIZE] (zero outside).
    const frames = try testing.allocator.alloc(f32, spec_frames * FFT_SIZE);
    defer testing.allocator.free(frames);
    const x = struct {
        fn at(i: isize) f32 {
            if (i < 0 or i >= n_out) return 0;
            return @sin(@as(f32, @floatFromInt(i)) * 0.01) * 0.5 + 0.1;
        }
    };
    for (0..spec_frames) |f| for (0..FFT_SIZE) |k| {
        frames[f * FFT_SIZE + k] = x.at(@as(isize, @intCast(f * HOP + k)) - FFT_SIZE / 2) * w[k];
    };
    var out: [n_out]f32 = undefined;
    overlapAdd(frames, spec_frames, &w, &out);
    for (out, 0..) |got, i| try testing.expectApproxEqAbs(x.at(@intCast(i)), got, 1e-5);
}

test "acemusic decoder: the flipped-kernel convolution is the plain one" {
    var g = Graph.init(testing.allocator, mlx.mlx_default_gpu_stream_new());
    defer g.deinit();
    var xs: [1 * 6 * 5 * 4]f32 = undefined;
    var ws: [3 * 3 * 3 * 4]f32 = undefined;
    for (&xs, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.37);
    for (&ws, 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i)) * 0.91);
    const x = try g.fromSlice(f32, &xs, &.{ 1, 6, 5, 4 });
    const w = try g.fromSlice(f32, &ws, &.{ 3, 3, 3, 4 });
    const want = try g.contiguous(try g.conv2d(x, w, 1, 1, 1, 1));
    const got = try g.contiguous(try directConv(&g, x, try flipSpatial(&g, w), 1));
    try ops.evalMany(&.{ want, got });
    try testing.expectEqualSlices(i32, ops.shape(want), ops.shape(got));
    const n: usize = 1 * 6 * 5 * 3;
    const a = mlx.mlx_array_data_float32(want).?[0..n];
    const b = mlx.mlx_array_data_float32(got).?[0..n];
    for (a, b) |p, q| try testing.expectApproxEqAbs(p, q, 1e-5);
}

test "acemusic decoder: each chunk reports, and a stop from the report ends the decode there" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try @import("plugin.zig").stageTinyPack(arena.allocator(), &tmp);
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var d = try Decoder.load(testing.allocator, try std.fs.path.join(arena.allocator(), &.{ root, "decoder" }), .float32, s);
    defer d.deinit();
    // 300 latents at the tiny pack's 128-frame chunks, 32 overlap: starts 0, 96, then 172 end-aligned.
    const lat = try fixture.randomF32(arena.allocator(), 1, 300 * LATENT, 0.5);
    const Seen = struct {
        calls: [4][2]u32 = undefined,
        n: usize = 0,
        fn step(ctx: ?*anyopaque, done: u32, total: u32) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            self.calls[self.n] = .{ done, total };
            self.n += 1;
            if (done == 2) return error.Cancelled;
        }
    };
    var seen: Seen = .{};
    try testing.expectError(error.Cancelled, d.decode(testing.allocator, lat, .{ .ctx = &seen, .step = Seen.step }));
    try testing.expectEqual(@as(usize, 2), seen.n);
    try testing.expectEqual([2]u32{ 1, 3 }, seen.calls[0]);
    try testing.expectEqual([2]u32{ 2, 3 }, seen.calls[1]);
}

test "acemusic decoder: the tensor blocks decode what the MLX-convolution blocks decode" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !@import("../../mlx/device.zig").naxAvailable()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try @import("plugin.zig").stageTinyPack(arena.allocator(), &tmp);
    const dir = try std.fs.path.join(arena.allocator(), &.{ root, "decoder" });
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    // 300 latents: two 128-frame chunks the kernels take (where the widths fit) and an end-aligned third.
    const lat = try fixture.randomF32(arena.allocator(), 7, 300 * LATENT, 0.5);
    var pcm: [2][]f32 = undefined;
    defer for (pcm) |p| testing.allocator.free(p);
    defer kernels.tensor_override = null;
    for (&pcm, [_]bool{ false, true }) |*p, on| {
        kernels.tensor_override = on;
        var d = try Decoder.load(testing.allocator, dir, .float16, s);
        defer d.deinit();
        try testing.expectEqual(on, d.tensor != null);
        p.* = try d.decode(testing.allocator, lat, .{});
    }
    try testing.expect(kernels.wide_engaged);
    try oracle.expectClose(pcm[1], pcm[0], 0.9999, 0.005, "tensor vs mlx blocks");
}

// Env-gated oracles: ACEMUSIC_TEST_MODEL + ACEMUSIC_DEC_*, fed by tests/dump_acemusic_fixtures.py.

fn oracleDecoder(dtype: Dtype) !Decoder {
    const dir = try oracle.part(testing.allocator, "decoder");
    defer testing.allocator.free(dir);
    return Decoder.load(testing.allocator, dir, dtype, mlx.mlx_default_gpu_stream_new());
}

test "acemusic decoder oracle: one FP32 chunk matches the reference's op order" {
    const a = testing.allocator;
    const lat = try oracle.raw(f32, a, .ACEMUSIC_DEC_LAT32);
    defer a.free(lat);
    const want = try oracle.raw(f32, a, .ACEMUSIC_DEC_AUDIO32);
    defer a.free(want);
    var d = try oracleDecoder(.float32);
    defer d.deinit();
    const got = try d.decode(a, lat, .{});
    defer a.free(got);
    try oracle.expectClose(got, want, 0.99999, 0.005, "fp32 chunk");
}

test "acemusic decoder oracle: three FP16 chunks, the last end-aligned, match the reference decode" {
    const a = testing.allocator;
    const lat = try oracle.raw(f32, a, .ACEMUSIC_DEC_LAT);
    defer a.free(lat);
    const want = try oracle.raw(f32, a, .ACEMUSIC_DEC_AUDIO);
    defer a.free(want);
    var d = try oracleDecoder(.float16);
    defer d.deinit();
    const got = try d.decode(a, lat, .{});
    defer a.free(got);
    try oracle.expectClose(got, want, 0.9995, 0.005, "fp16 chunks");
}

test "acemusic decoder: a five-second partial chunk fits the request working set" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !@import("../../mlx/device.zig").naxAvailable()) return error.SkipZigTest;
    const a = testing.allocator;
    const dir = try oracle.part(a, "decoder");
    defer a.free(dir);
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var d = try Decoder.load(a, dir, .float16, s);
    defer d.deinit();
    const latent = try fixture.randomF32(a, 7, 125 * LATENT, 0.5);
    defer a.free(latent);
    var before: usize = 0;
    var peak: usize = 0;
    try mlx.check(mlx.mlx_get_active_memory(&before));
    try mlx.check(mlx.mlx_reset_peak_memory());
    const pcm = try d.decode(a, latent, .{});
    defer a.free(pcm);
    try mlx.check(mlx.mlx_get_peak_memory(&peak));
    try testing.expect(peak -| before <= @import("config.zig").workingSet(5));
}
