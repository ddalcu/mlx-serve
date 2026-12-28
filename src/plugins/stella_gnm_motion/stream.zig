//! One motion timeline: both sides' audio, the clip statistics the frontend normalizes against and the motion
//! already emitted, so a chunk continues the ones before it. A request without a session runs the same path once,
//! over its whole clip, as the reference does.

const std = @import("std");
const abi = @import("../../abi/media.zig");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const config = @import("config.zig");
const frontend = @import("frontend.zig");
const Flow = @import("flow.zig").Flow;
const ears = @import("ears.zig");
const normal = @import("noise.zig").normal;
const ane_mod = @import("ane.zig");

const Array = ops.Array;
const Graph = ops.Graph;
const Allocator = std.mem.Allocator;
const n_mels = frontend.n_mels;
const mel_hz = config.mel_hz;

/// Emitted audio each chunk runs the flow over again, clamped to what it emitted.
const history_ms = 2400;
/// Mel rows read before the first token's frame, past the stem's own reach.
const stem_margin_rows = 16;
/// Span of a session's mel and pitch statistics.
const stats_seconds = 10;
/// A session's statistics never anchor below speech level, else silence would be normalized up into speech.
const mel_top_floor = -1.0;
const rms_floor = 0.02;
const wavlm_floor = 0.003;
/// A live window quieter than this is absent audio (the model's own encoding for a silent partner).
const silence = 1e-4;
/// The longest clip one request may hold.
pub const max_samples = 300 * frontend.sample_rate;
const seed = 21;

pub const Model = struct {
    pack: config.Pack,
    front: *const frontend.Frontend,
    ears: *ears.Ears,
    flow: Flow,
    s: ops.Stream,
    /// Serves the chunk instead of MLX, which is then never called.
    ane: ?*ane_mod.Ane = null,
};

/// One side's audio and what was computed from the parts that can no longer change.
pub const Track = struct {
    /// 16 kHz samples; `pcm.items[0]` is sample `start`.
    pcm: std.ArrayList(f32) = .empty,
    start: u64 = 0,
    total: u64 = 0,
    /// Complete mel rows; `mel.items[0]` is row `mel0`.
    mel: std.ArrayList([n_mels]f32) = .empty,
    mel0: u64 = 0,
    /// Complete pitch frames; `pitch.items[0]` is frame `pitch0`.
    pitch: std.ArrayList(frontend.Pitch) = .empty,
    pitch0: u64 = 0,
    resampler: ?frontend.Resampler = null,
    /// Any audio was ever handed to this side.
    heard: bool = false,

    pub fn deinit(t: *Track, a: Allocator) void {
        t.pcm.deinit(a);
        t.mel.deinit(a);
        t.pitch.deinit(a);
        if (t.resampler) |*r| r.deinit(a);
    }

    /// Add `in` (at `rate`) as 16 kHz samples.
    pub fn push(t: *Track, a: Allocator, in: []const f32, rate: u32, flush: bool) !void {
        const before = t.pcm.items.len;
        if (rate == frontend.sample_rate) {
            try t.pcm.appendSlice(a, in);
        } else {
            if (t.resampler == null) t.resampler = try .init(a, rate, frontend.sample_rate);
            try t.resampler.?.push(a, in, flush, &t.pcm);
        }
        t.total += t.pcm.items.len - before;
    }

    fn pad(t: *Track, a: Allocator, to: u64) !void {
        if (to <= t.total) return;
        try t.pcm.appendNTimes(a, 0, @intCast(to - t.total));
        t.total = to;
    }

    /// Compute the rows and frames whose whole window has arrived.
    pub fn finalize(t: *Track, a: Allocator, front: *const frontend.Frontend, fps: u32) !void {
        var j = t.mel0 + t.mel.items.len;
        var end = j;
        while (frontend.melCenter(end) + 256 <= t.total) end += 1;
        if (end > j) front.melRows(t.pcm.items, t.start, j, try t.mel.addManyAsSlice(a, @intCast(end - j)));
        j = t.pitch0 + t.pitch.items.len;
        while (frontend.frameCenter(j, fps) + 320 <= t.total) : (j += 1) try t.pitch.append(a, frontend.pitch(t.pcm.items, t.start, j, fps));
    }

    /// Rows `from..from+out.len`: the finished ones, and the rest against silence past the end.
    fn melWindow(t: *const Track, front: *const frontend.Frontend, from: u64, out: [][n_mels]f32) void {
        const have = t.mel0 + t.mel.items.len;
        const n: usize = @intCast(@min(out.len, have -| from));
        @memcpy(out[0..n], t.mel.items[@intCast(from - t.mel0)..][0..n]);
        if (n < out.len) front.melRows(t.pcm.items, t.start, from + n, out[n..]);
    }

    fn pitchWindow(t: *const Track, from: u64, out: []frontend.Pitch, fps: u32) void {
        for (out, from..) |*p, i| p.* = if (i < t.pitch0 + t.pitch.items.len) t.pitch.items[@intCast(i - t.pitch0)] else frontend.pitch(t.pcm.items, t.start, i, fps);
    }

    /// Drop what no later chunk reads: audio before sample `keep`, and rows and frames older than both the
    /// statistics and frame `oldest`.
    fn trim(t: *Track, keep: u64, oldest: u64, fps: u32) void {
        const n: usize = @intCast(@min(keep -| t.start, t.pcm.items.len));
        t.pcm.replaceRangeAssumeCapacity(0, n, &.{});
        t.start += n;
        const rows: usize = @intCast(@min(t.mel.items.len -| stats_seconds * mel_hz, oldest * (mel_hz / fps) -| t.mel0));
        t.mel.replaceRangeAssumeCapacity(0, rows, &.{});
        t.mel0 += rows;
        const frames: usize = @intCast(@min(t.pitch.items.len -| stats_seconds * fps, oldest -| t.pitch0));
        t.pitch.replaceRangeAssumeCapacity(0, frames, &.{});
        t.pitch0 += frames;
    }
};

pub const Session = struct {
    self: Track = .{},
    partner: Track = .{},
    /// The next motion frame to emit.
    next: u64 = 0,
    /// Unit noise and normalized motion of the last frames before `next`, `motion_dim` per frame.
    z: std.ArrayList(f32) = .empty,
    y: std.ArrayList(f32) = .empty,
    /// The output filter's last frame and its rate of change; empty before the first frame.
    smoothed: std.ArrayList(f32) = .empty,

    pub fn deinit(s: *Session, a: Allocator) void {
        s.self.deinit(a);
        s.partner.deinit(a);
        s.z.deinit(a);
        s.y.deinit(a);
        s.smoothed.deinit(a);
    }
};

pub const Input = struct {
    params: config.Params,
    /// Mono PCM at `params.sample_rate`; either may be empty.
    self: []const f32,
    partner: []const f32,
    /// A session's chunk; false = the whole clip in one request.
    live: bool,
    /// Whose boundary a whole clip polls between its stages. Null for a session: a job run at a boundary could move
    /// or evict it.
    turn: ?*const abi.Progress = null,
};

pub const Output = struct {
    /// The first frame's index on the session's timeline.
    start: u64,
    /// `motion_dim` values per frame, denormalized.
    motion: []f32,
};

/// Frame count covering `samples`, rounded half to even as the reference rounds.
fn roundFrames(samples: u64, fps: u32) u64 {
    const x = samples * fps;
    const q = x / frontend.sample_rate;
    const r = 2 * (x % frontend.sample_rate);
    return q + @intFromBool(r > frontend.sample_rate or (r == frontend.sample_rate and q % 2 == 1));
}

/// Append `in`'s audio to `s` and emit the frames it completes (`out.motion` is the caller's).
pub fn chunk(a: Allocator, m: Model, s: *Session, in: Input) !Output {
    const flush = in.params.final or !in.live;
    s.self.heard = s.self.heard or in.self.len > 0;
    s.partner.heard = s.partner.heard or in.partner.len > 0;
    try s.self.push(a, in.self, in.params.sample_rate, flush);
    try s.partner.push(a, in.partner, in.params.sample_rate, flush);
    const total = @max(s.self.total, s.partner.total);
    try s.self.pad(a, total);
    try s.partner.pad(a, total);
    const fps = m.pack.fps;
    const rows_per_frame = mel_hz / fps;
    try s.self.finalize(a, m.front, fps);
    try s.partner.finalize(a, m.front, fps);

    const lead = m.pack.lookahead;
    const whole = total * fps / frontend.sample_rate;
    const covered = if (flush) roundFrames(total, fps) else whole -| lead;
    if (covered <= s.next) return .{ .start = s.next, .motion = try a.alloc(f32, 0) };

    const dim: usize = m.pack.motion_dim;
    const new: usize = @intCast(covered - s.next);
    const past = s.z.items.len / dim;
    const tokens = past + new;
    const first = s.next - past;
    const from = first -| stem_margin_rows / rows_per_frame;
    const until = @min(first + tokens + lead, if (flush) covered else whole);
    const span: usize = @intCast(until - from);

    var g = Graph.init(a, m.s);
    defer g.deinit();
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const scratch = arena.allocator();

    // Conditioning: both sides' mel for the stem, then prosody, words and affect per frame.
    const rest_dim: usize = 8 + 2 * m.pack.wavlm_dim + m.pack.affect_dim;
    const rest = try scratch.alloc(f32, span * rest_dim);
    var mel: [2][][n_mels]f32 = undefined;
    var absent: [2]bool = undefined;
    for ([_]*Track{ &s.self, &s.partner }, &mel, &absent, 0..) |track, *side_mel, *none, side| {
        const rows = try scratch.alloc([n_mels]f32, span * rows_per_frame);
        side_mel.* = rows;
        const prosody = try scratch.alloc([4]f32, span);
        const words = try scratch.alloc(f32, span * m.pack.wavlm_dim);
        none.* = !track.heard or (in.live and quiet(track, from * frontend.sample_rate / fps));
        if (none.*) {
            for (rows) |*r| r.* = @splat(-2.5);
            @memset(prosody, .{ -4, 0, 0, 0 });
            @memset(words, 0);
        } else {
            try frontendFeatures(a, m, track, in.live, from, rows, prosody);
            try wordFeatures(&g, a, m, track, in.live, from, words, in.turn);
        }
        const w: usize = m.pack.wavlm_dim;
        for (0..span) |i| {
            const row = rest[i * rest_dim ..][0..rest_dim];
            for (0..4) |k| {
                const p = side * 4 + k;
                row[p] = std.math.clamp((prosody[i][k] - m.pack.p_mean[p]) / m.pack.p_std[p], -6, 6);
            }
            @memcpy(row[8 + side * w ..][0..w], words[i * w ..][0..w]);
            @memcpy(row[8 + 2 * w ..], in.params.affect[0..m.pack.affect_dim]);
        }
    }

    // Noise: the history keeps the values it was drawn with.
    const noise = try scratch.alloc(f32, tokens * dim);
    @memcpy(noise[0 .. past * dim], s.z.items[s.z.items.len - past * dim ..]);
    drawNoise(m.pack, s.next, noise[0 .. past * dim], noise[past * dim ..]);
    const start_noise = try scratch.alloc(f32, noise.len);
    var pack = m.pack;
    pack.temp_expr = in.params.temperature orelse pack.temp_expr;
    temper(pack, noise, start_noise);
    const known = s.y.items[s.y.items.len - past * dim ..];
    const y = if (m.ane) |ane| blk: {
        var stems: [2][]const f32 = undefined;
        for (&stems, mel, absent) |*stem, rows, none| stem.* = try ane.stem(scratch, rows[0..if (none) @min(rows.len, ane_mod.settled_rows) else rows.len]);
        // The programs take 96 frames, so a long request is sampled in steps of 1.6 s over one draw of noise and one set
        // of features, each clamped to the frames before it. With less than half a window of those the head jolts.
        const y = try scratch.alloc(f32, tokens * dim);
        @memcpy(y[0..known.len], known);
        var at = past;
        while (at < tokens) {
            const end = @min(tokens, at + @max(ane_mod.frames / 2, ane_mod.frames -| at));
            const begin = end -| ane_mod.frames;
            const heard: ane_mod.Features = .{ .stems = stems, .rest = rest, .first = @intCast(first + begin - from + lead), .span = span };
            try ane.sample(heard, start_noise[begin * dim .. end * dim], y[begin * dim .. at * dim], in.params.cfg, y[at * dim .. end * dim]);
            at = end;
        }
        break :blk y[known.len..];
    } else try sampleGpu(&g, m, in, mel, rest, @intCast(first - from), start_noise, known);

    const motion = try a.alloc(f32, new * dim);
    errdefer a.free(motion);
    for (motion, y, 0..) |*out, v, i| out.* = v * m.pack.y_std[i % dim] + m.pack.y_mean[i % dim];
    if (m.pack.one_euro) |filter| {
        const first_frame = s.smoothed.items.len == 0;
        if (first_frame) try s.smoothed.resize(a, 2 * dim);
        oneEuro(filter, m.pack.extraDims(), fps, s.smoothed.items, first_frame, motion);
    }

    const start = s.next;
    try s.z.appendSlice(a, noise[past * dim ..]);
    try s.y.appendSlice(a, y);
    const history = history_ms * fps / 1000;
    const drop = (s.z.items.len / dim -| history) * dim;
    s.z.replaceRangeAssumeCapacity(0, drop, &.{});
    s.y.replaceRangeAssumeCapacity(0, drop, &.{});
    s.next = covered;
    if (in.live) {
        const oldest = s.next -| (history + stem_margin_rows / rows_per_frame);
        const keep = @min(oldest * frontend.sample_rate / fps, total -| m.ears.reads().context) -| frontend.sample_rate;
        s.self.trim(keep, oldest, fps);
        s.partner.trim(keep, oldest, fps);
    }
    return .{ .start = start, .motion = motion };
}

/// The new frames, sampled by MLX: the conditioning of the span (`skip` frames before the first sampled one), then the
/// flow. Good as long as `g`.
fn sampleGpu(g: *Graph, m: Model, in: Input, mel: [2][]const [n_mels]f32, rest: []const f32, skip: c_int, noise: []const f32, known: []const f32) ![]const f32 {
    const dim: c_int = @intCast(m.pack.motion_dim);
    const tokens = @divExact(@as(c_int, @intCast(noise.len)), dim);
    const span: c_int = @intCast(mel[0].len / (mel_hz / m.pack.fps));
    var stems: [2]Array = undefined;
    for (mel, &stems) |rows, *stem|
        stem.* = try m.flow.stem(g, try g.fromSlice(f32, std.mem.bytesAsSlice(f32, std.mem.sliceAsBytes(rows)), &.{ 1, @intCast(rows.len), n_mels }));
    const features = try g.concat(&.{ stems[0], stems[1], try g.fromSlice(f32, rest, &.{ 1, span, @divExact(@as(c_int, @intCast(rest.len)), span) }) }, 2);
    const cond = try g.sliceAxis(try m.flow.condition(g, features), 1, skip, skip + tokens);
    const uncond: ?Array = if (in.params.cfg == 1) null else blk: {
        const zero = try g.zeros(&.{ 1, tokens, ops.shape(features)[2] }, .float32);
        break :blk try m.flow.condition(g, zero);
    };
    const past = @divExact(@as(c_int, @intCast(known.len)), dim);
    const y: ?Array = if (past > 0) try g.fromSlice(f32, known, &.{ 1, past, dim }) else null;
    const sampled = try g.contiguous(try m.flow.sample(g, cond, uncond, try g.fromSlice(f32, noise, &.{ 1, tokens, dim }), y, in.params.steps, in.params.cfg, in.turn));
    try ops.eval(sampled);
    return (mlx.mlx_array_data_float32(sampled) orelse return error.MlxFailure)[0 .. noise.len - known.len];
}

/// Whether nothing from sample `from` on rises above silence.
fn quiet(t: *const Track, from: u64) bool {
    for (t.pcm.items[@intCast(@min(from -| t.start, t.pcm.items.len))..]) |v| if (@abs(v) >= silence) return false;
    return true;
}

/// Normalized mel rows and prosody of frames `from..`, against the session's (or the clip's) statistics.
pub fn frontendFeatures(a: Allocator, m: Model, t: *const Track, live: bool, from: u64, rows: [][n_mels]f32, prosody: [][4]f32) !void {
    const until = from + prosody.len;
    const fps = m.pack.fps;
    const per = mel_hz / fps;
    // The last ten seconds, never less than the window, never before what was kept.
    const first = if (live) @max(@min(from, until -| stats_seconds * fps), t.pitch0, (t.mel0 + per - 1) / per) else 0;
    const all = try a.alloc([n_mels]f32, @intCast((until - first) * per));
    defer a.free(all);
    t.melWindow(m.front, first * per, all);
    const frames = try a.alloc(frontend.Pitch, @intCast(until - first));
    defer a.free(frames);
    t.pitchWindow(first, frames, fps);

    const values = try a.alloc(f32, all.len * n_mels);
    defer a.free(values);
    @memcpy(values, std.mem.bytesAsSlice(f32, std.mem.sliceAsBytes(all)));
    var top = frontend.percentile(values, 98);
    for (frames, values[0..frames.len]) |p, *v| v.* = p.rms;
    var rms_ref = @max(frontend.percentile(values[0..frames.len], 95), 1e-4);
    if (live) {
        top = @max(top, mel_top_floor);
        rms_ref = @max(rms_ref, rms_floor);
    }
    var voiced: usize = 0;
    for (frames) |p| if (frontend.f0(p, rms_ref)) |hz| {
        values[voiced] = hz;
        voiced += 1;
    };
    const f0_ref = if (voiced > 0) frontend.percentile(values[0..voiced], 50) else 1;

    const skip: usize = @intCast(from - first);
    @memcpy(rows, all[skip * per ..]);
    frontend.normalizeMel(rows, top);
    frontend.prosody(frames[skip..], rms_ref, f0_ref, prosody);
}

/// What the ears hear in the frames from `from`, projected and read at their centers. A live chunk reads a recent
/// window; long audio is read in pieces blended over their two shared seconds.
pub fn wordFeatures(g: *Graph, a: Allocator, m: Model, t: *const Track, live: bool, from: u64, out: []f32, turn: ?*const abi.Progress) !void {
    const width: usize = m.pack.wavlm_dim;
    const reads = m.ears.reads();
    const base, const length = m.ears.window(t.total, if (live) from * frontend.sample_rate / m.pack.fps else null, t.start);
    const audio = try a.alloc(f32, length);
    defer a.free(audio);
    frontend.window(t.pcm.items, t.start, base, audio);

    const shared = 2 * frontend.sample_rate;
    const piece = if (m.ane != null) ane_mod.samples else reads.piece;
    const hop = piece - shared;
    const overlap = shared / reads.grid * reads.rows;
    const count = (length - reads.tail) / reads.grid * reads.rows;
    const acc = try a.alloc(f32, count * width);
    defer a.free(acc);
    const weight = try a.alloc(f32, count);
    defer a.free(weight);
    @memset(acc, 0);
    @memset(weight, 0);
    var at: usize = 0;
    while (true) {
        const end = @min(length, at + piece);
        const seg = audio[at..end];
        var scope = g.scope();
        defer scope.deinit();
        var heard: []const f32 = &.{};
        defer if (m.ane != null) a.free(heard);
        if (m.ane) |ane| heard = try ane.hear(a, seg) else {
            const features = try m.ears.encode(&scope, seg, if (live) wavlm_floor else 0);
            const projected = try scope.contiguous(try ears.project(&scope, m.flow.w, features));
            try ops.eval(projected);
            const data = mlx.mlx_array_data_float32(projected) orelse return error.MlxFailure;
            heard = data[0 .. @as(usize, @intCast(ops.shape(projected)[0])) * width];
        }
        const offset = at / reads.grid * reads.rows;
        const rows = heard.len / width;
        const n = @min(rows, count - offset);
        const last: f32 = @floatFromInt(overlap - 1);
        for (0..n) |i| {
            var w: f32 = 1;
            if (n > overlap) {
                if (at > 0 and i < overlap) w = 0.05 + 0.95 * @as(f32, @floatFromInt(i)) / last;
                if (end < length and i >= n - overlap) w = 1 - 0.95 * @as(f32, @floatFromInt(i - (n - overlap))) / last;
            }
            weight[offset + i] += w;
            for (acc[(offset + i) * width ..][0..width], heard[i * width ..][0..width]) |*d, v| d.* += v * w;
        }
        if (turn) |p| if (p.boundary(p.ctx)) return error.ClientLeft;
        if (end == length) break;
        // The last piece ends with the audio.
        at = if (at + hop + piece <= length) at + hop else length - piece;
    }
    for (0..count) |i| for (acc[i * width ..][0..width]) |*v| {
        v.* /= @max(weight[i], 1e-6);
    };
    readAt(m, acc, base, from, out);
}

/// `readings` of the window from sample `base` at the centers of the frames from `from`.
fn readAt(m: Model, readings: []const f32, base: i64, from: u64, out: []f32) void {
    const width: usize = m.pack.wavlm_dim;
    const count = readings.len / width;
    for (0..out.len / width) |k| {
        const x = std.math.clamp(m.ears.position(from + k, m.pack.fps, base), 0, @max(@as(f64, @floatFromInt(count)) - 1.001, 0));
        const lo: usize = @intFromFloat(x);
        const hi = @min(lo + 1, count - 1);
        const u: f32 = @floatCast(x - @as(f64, @floatFromInt(lo)));
        for (out[k * width ..][0..width], readings[lo * width ..][0..width], readings[hi * width ..][0..width]) |*d, p, q|
            d.* = std.math.clamp(p * (1 - u) + q * u, -6, 6);
    }
}

/// Unit normal noise for the frames from `start`, filtered as AR(1) with the pack's rho continuing `before`.
pub fn drawNoise(pack: config.Pack, start: u64, before: []const f32, out: []f32) void {
    const dim: usize = pack.motion_dim;
    normal(@as(u64, seed) ^ (start *% 0x9e3779b97f4a7c15), out);
    if (pack.rho_head <= 0 and pack.rho_expr <= 0) return;
    const extra = pack.extraDims();
    for (out, 0..) |*v, i| {
        const c = i % dim;
        const is_head = c < config.head_dims or (extra > 0 and c + extra >= dim);
        const rho = if (is_head) pack.rho_head else pack.rho_expr;
        const prev = if (i >= dim) out[i - dim] else if (before.len >= dim) before[before.len - dim + i] else continue;
        v.* = rho * prev + @sqrt(1 - rho * rho) * v.*;
    }
}

/// The starting noise from unit noise: head, gaze and optional 3D translation/body channels scaled by `temp_head`,
/// expressions by `temp_expr`.
pub fn temper(pack: config.Pack, unit: []const f32, out: []f32) void {
    const dim: usize = pack.motion_dim;
    const extra = pack.extraDims();
    for (unit, out, 0..) |v, *o, i| {
        const c = i % dim;
        const is_head = c < config.head_dims or (extra > 0 and c + extra >= dim);
        o.* = v * if (is_head) pack.temp_head else pack.temp_expr;
    }
}

/// The reference's causal One-Euro filter over denormalized frames, the gaze clamped to its range
/// first. `extra_dims` = trailing translation/body channels filtered like head rotation. `state` = the last output
/// then its rate of change, one each per dimension; `first` starts a timeline.
pub fn oneEuro(p: config.OneEuro, extra_dims: usize, fps: u32, state: []f32, first: bool, motion: []f32) void {
    const dim = state.len / 2;
    const rate: f32 = @floatFromInt(fps);
    const d_alpha = alpha(p.d_cutoff, rate);
    var at: usize = 0;
    while (at < motion.len) : (at += dim) {
        const start = first and at == 0;
        for (motion[at..][0..dim], state[0..dim], state[dim..], 0..) |*x, *last, *change, i| {
            const part = if (extra_dims > 0 and i + extra_dims >= dim) 0 else i;
            const fc: f32, const beta: f32 = switch (part) {
                0...2 => .{ p.head_fc, p.head_beta },
                3, 4 => .{ p.gaze_fc, p.gaze_beta },
                5...68 => .{ p.eye_fc, p.eye_beta },
                else => .{ p.lower_fc, p.lower_beta },
            };
            const v = if (i == 3 or i == 4) std.math.clamp(x.*, -0.25, 0.25) else x.*;
            if (start) {
                last.* = v;
                change.* = 0;
            } else {
                change.* = d_alpha * ((v - last.*) * rate) + (1 - d_alpha) * change.*;
                const a = alpha(fc + beta * @abs(change.*), rate);
                last.* = a * v + (1 - a) * last.*;
            }
            x.* = last.*;
        }
    }
}

/// The smoothing factor of a `fc` Hz low-pass sampled at `rate`.
fn alpha(fc: f32, rate: f32) f32 {
    return 1.0 / (1.0 + rate / (2.0 * std.math.pi * fc));
}

// ── tests ──

const testing = std.testing;

test "stella stream: frame counts round half to even" {
    try testing.expectEqual(@as(u64, 30), roundFrames(32000, 15));
    try testing.expectEqual(@as(u64, 2), roundFrames(1600, 15));
    try testing.expectEqual(@as(u64, 4), roundFrames(4800, 15));
    try testing.expectEqual(@as(u64, 3), roundFrames(3200, 15));
    try testing.expectEqual(@as(u64, 0), roundFrames(0, 15));
    try testing.expectEqual(@as(u64, 6), roundFrames(3200, 30));
    try testing.expectEqual(@as(u64, 60), roundFrames(32000, 30));
}

test "stella stream: the One-Euro filter matches the reference, in one piece or across chunks" {
    const p: config.OneEuro = .{ .head_fc = 1, .head_beta = 0.6, .gaze_fc = 0.8, .gaze_beta = 0.8, .eye_fc = 2.5, .eye_beta = 0.4, .lower_fc = 7.5, .lower_beta = 1.2, .d_cutoff = 1 };
    const dim = 126;
    var whole: [6 * dim]f32 = undefined;
    for (&whole, 0..) |*v, k| v.* = @floatCast(0.6 * @sin(0.7 * @as(f64, @floatFromInt(k / dim)) + 0.3 * @as(f64, @floatFromInt(k % dim))));
    var pieces = whole;
    var state: [2 * dim]f32 = undefined;
    oneEuro(p, 0, 30, &state, true, &whole);
    for ([_]struct { f: usize, i: usize, v: f32 }{
        .{ .f = 0, .i = 3, .v = 0.25 },        .{ .f = 0, .i = 10, .v = 0.084672004 },
        .{ .f = 1, .i = 0, .v = 0.122106276 }, .{ .f = 1, .i = 3, .v = 0.25 },
        .{ .f = 2, .i = 2, .v = 0.445912302 }, .{ .f = 2, .i = 68, .v = 0.361995757 },
        .{ .f = 3, .i = 4, .v = 0.140197977 }, .{ .f = 3, .i = 69, .v = -0.306106329 },
        .{ .f = 5, .i = 0, .v = 0.209877819 }, .{ .f = 5, .i = 3, .v = -0.101232842 },
        .{ .f = 5, .i = 5, .v = -0.435763657 }, .{ .f = 5, .i = 125, .v = 0.0763360932 },
    }) |g| try testing.expectApproxEqAbs(g.v, whole[g.f * dim + g.i], 1e-6);

    oneEuro(p, 0, 30, &state, true, pieces[0 .. 2 * dim]);
    oneEuro(p, 0, 30, &state, false, pieces[2 * dim ..]);
    try testing.expectEqualSlices(f32, &whole, &pieces);
}

test "stella stream: head translation and body channels are tempered and filtered as the head, whatever the frame's width" {
    const p: config.OneEuro = .{ .head_fc = 1, .head_beta = 0.6, .gaze_fc = 0.8, .gaze_beta = 0.8, .eye_fc = 2.5, .eye_beta = 0.4, .lower_fc = 7.5, .lower_beta = 1.2, .d_cutoff = 1 };
    // One expression channel between the gaze and the rest.
    inline for (.{ .{ true, false, 9 }, .{ false, true, 26 }, .{ true, true, 29 } }) |case| {
        const translation, const body, const dim = case;
        const pack: config.Pack = .{ .lookahead = 0, .layers = 1, .heads = 1, .motion_dim = dim, .has_translation = translation, .has_body = body, .wavlm_dim = 2, .affect_dim = 0, .temp_head = 0.5, .temp_expr = 2, .y_mean = &.{}, .y_std = &.{}, .p_mean = undefined, .p_std = undefined };
        const unit: [dim]f32 = @splat(1);
        var out: [dim]f32 = undefined;
        temper(pack, &unit, &out);
        for (out, 0..) |v, c| try testing.expectEqual(@as(f32, if (c == 5) 2 else 0.5), v);

        var motion: [3 * dim]f32 = undefined;
        for (&motion, 0..) |*v, k| v.* = @floatFromInt(k / dim);
        var state: [2 * dim]f32 = undefined;
        oneEuro(p, pack.extraDims(), 30, &state, true, &motion);
        const last = motion[2 * dim ..];
        for (last[6..]) |v| try testing.expectEqual(last[0], v);
        try testing.expect(last[5] != last[0]);
    }
}

test "stella stream: temperatures scale the head and gaze noise apart from the expressions" {
    var pack: config.Pack = .{ .lookahead = 0, .layers = 1, .heads = 1, .motion_dim = 7, .wavlm_dim = 2, .affect_dim = 0, .temp_head = 0.5, .temp_expr = 2, .y_mean = &.{}, .y_std = &.{}, .p_mean = undefined, .p_std = undefined };
    const unit: [14]f32 = @splat(1);
    var out: [14]f32 = undefined;
    temper(pack, &unit, &out);
    try testing.expectEqualSlices(f32, &.{ 0.5, 0.5, 0.5, 0.5, 0.5, 2, 2, 0.5, 0.5, 0.5, 0.5, 0.5, 2, 2 }, &out);
    pack.temp_head = 1;
    pack.temp_expr = 1;
    temper(pack, &unit, &out);
    try testing.expectEqualSlices(f32, &unit, &out);
}
