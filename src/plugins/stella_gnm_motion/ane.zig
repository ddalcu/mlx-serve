//! A live chunk on the Neural Engine: Qwen's ears over their five-second window with the pack's projection, and the
//! whole guided sampler, one fp16 program each; the mel stem runs on the CPU. MLX only at load, so a chunk runs on its
//! caller's thread and the GPU stays free for chat. The flow only looks back, so a chunk shorter than `frames` sits at
//! its start and what follows it is never read.

const std = @import("std");
const abi = @import("../../abi/host.zig");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const mil = @import("../../sdk/ane/mil.zig");
const log = @import("../../sdk/util/log.zig");
const Weights = @import("../../sdk/weights/resident.zig").Weights;
const config = @import("config.zig");
const frontend = @import("frontend.zig");
const get = @import("wavlm.zig").get;

const Allocator = std.mem.Allocator;
const Var = mil.Var;
const Whisper = frontend.Whisper;

/// Frames one call samples, the history it continues included.
pub const frames = 96;
/// The sampler's midpoint steps.
pub const steps = 6;
/// Audio one call hears.
pub const samples = seconds * frontend.sample_rate;
const seconds = 5;
const per_second = 13;
const readings = seconds * per_second;
const chunk_rows = Whisper.mels;
const mel_frames = frontend.sample_rate / Whisper.hop;
const eps = 1e-5;
/// Channels each of the flow's stems gives a frame.
const stem_dim = 128;
/// Mel rows after which the stem of a constant input, a silent side's, repeats.
pub const settled_rows = 14;

pub const Error = error{AneFailed};

fn io() std.Io {
    return std.Io.Threaded.global_single_threaded.io();
}

/// First come, first served: with one chunk in flight a session, nobody waits behind another's second.
const Turn = struct {
    lock: std.Io.Mutex = .init,
    moved: std.Io.Condition = .init,
    last: u64 = 0,
    now: u64 = 0,

    fn take(t: *Turn) void {
        t.lock.lockUncancelable(io());
        defer t.lock.unlock(io());
        const mine = t.last;
        t.last += 1;
        while (t.now != mine) t.moved.waitUncancelable(io(), &t.lock);
    }

    fn leave(t: *Turn) void {
        t.lock.lockUncancelable(io());
        defer t.lock.unlock(io());
        t.now += 1;
        t.moved.broadcast(io());
    }
};

/// One loaded program with a surface for each of its inputs and for its output `y`, for one caller at a time (`turn`).
fn Net(comptime Port: type) type {
    return struct {
        const Self = @This();
        const none: abi.AneSurfaceView = .{};

        host: *const abi.HostAne,
        program: *abi.AneProgram,
        request: ?*abi.AneRequest = null,
        layout: std.EnumArray(Port, abi.AneIo) = .initUndefined(),
        surface: std.EnumArray(Port, abi.AneSurfaceView) = .initFill(none),
        turn: Turn = .{},

        /// Takes `draft`'s weights.
        fn init(host: *const abi.HostAne, name: [*:0]const u8, draft: *Draft) !Self {
            var err: [512]u8 = @splat(0);
            errdefer log.warn("stella motion: the Neural Engine does not take {s}: {s}\n", .{ name, std.mem.sliceTo(&err, 0) });
            const bytes = draft.weights.bytes.items;
            draft.weights.bytes = .empty;
            var net: Self = .{
                .host = host,
                .program = host.program_create(host.ctx, name, draft.text.ptr, bytes.ptr, bytes.len, 1, null, &err, err.len) orelse return error.AneFailed,
            };
            errdefer net.deinit();
            var bound: [2][std.enums.values(Port).len]?*abi.AneSurface = undefined;
            var count: [2]u32 = .{ 0, 0 };
            for ([_]bool{ false, true }, &bound, &count) |output, *surfaces, *n| {
                while (n.* < host.program_io_count(host.ctx, net.program, 0, output)) : (n.* += 1) {
                    var layout: abi.AneIo = undefined;
                    if (!host.program_io(host.ctx, net.program, 0, output, n.*, &layout)) return error.AneFailed;
                    const port = std.meta.stringToEnum(Port, std.mem.sliceTo(&layout.name, 0)) orelse return error.AneFailed;
                    if (layout.dtype != 0) return error.AneFailed;
                    net.layout.set(port, layout);
                    if (!host.surface_create(host.ctx, @intCast(layout.batch_stride * layout.batches), net.surface.getPtr(port))) return error.AneFailed;
                    surfaces[n.*] = net.surface.get(port).surface;
                }
            }
            net.request = host.request_create(host.ctx, net.program, 0, 0, &bound[0], count[0], &bound[1], count[1], &err, err.len) orelse return error.AneFailed;
            log.info("stella motion: {s} on the Neural Engine ({d:.1} s{s})\n", .{ name, host.program_compile_seconds(host.ctx, net.program), if (host.program_cache_hit(host.ctx, net.program)) ", cached" else "" });
            return net;
        }

        fn deinit(net: *Self) void {
            net.host.request_free(net.host.ctx, net.request);
            for (net.surface.values) |s| net.host.surface_release(net.host.ctx, s.surface);
            net.host.program_free(net.host.ctx, net.program);
        }

        /// The values of one row, across the last axis.
        fn row(net: *const Self, port: Port, b: usize, c: usize, h: usize) [*]f16 {
            const l = net.layout.getPtrConst(port);
            return @ptrCast(@alignCast(net.surface.getPtrConst(port).base.? + b * l.batch_stride + c * l.plane_stride + h * l.row_stride));
        }

        /// `values` [n][dim], frame by frame, across the port's first n columns.
        fn put(net: *const Self, port: Port, dim: usize, values: []const f32) void {
            for (0..dim) |c| {
                const out = net.row(port, 0, c, 0);
                for (0..values.len / dim) |t| out[t] = @floatCast(values[t * dim + c]);
            }
        }

        fn eval(net: *Self) Error!void {
            var err: [512]u8 = @splat(0);
            if (net.host.request_eval(net.host.ctx, net.request.?, &err, err.len)) return;
            log.err("stella motion: the Neural Engine failed: {s}\n", .{std.mem.sliceTo(&err, 0)});
            return error.AneFailed;
        }
    };
}

/// One causal convolution of the mel stem over five rows, its norm and SiLU.
const Conv = struct {
    const reach = 5;
    in: usize,
    stride: usize,
    /// [out][reach * in].
    w: []const f32,
    b: []const f32,
    scale: []const f32,
    shift: []const f32,

    /// `x` [rows][in] after `reach - stride` zero rows, to [rows / stride][out].
    fn run(c: Conv, a: Allocator, x: []const f32) ![]f32 {
        const lead = (reach - c.stride) * c.in;
        const padded = try a.alloc(f32, lead + x.len);
        @memset(padded[0..lead], 0);
        @memcpy(padded[lead..], x);
        const out = try a.alloc(f32, x.len / c.in / c.stride * c.b.len);
        const taps = reach * c.in;
        // Channel by channel: one channel's weights and every frame fit the first cache, all the weights do not.
        for (c.b, 0..) |bias, o| for (0..out.len / c.b.len) |t| {
            out[t * c.b.len + o] = bias + dot(c.w[o * taps ..][0..taps], padded[t * c.stride * c.in ..][0..taps]);
        };
        for (0..out.len / c.b.len) |t| {
            const y = out[t * c.b.len ..][0..c.b.len];
            var mean: f32 = 0;
            for (y) |v| mean += v;
            mean /= @floatFromInt(y.len);
            var variance: f32 = 0;
            for (y) |v| variance += (v - mean) * (v - mean);
            const over = 1 / @sqrt(variance / @as(f32, @floatFromInt(y.len)) + eps);
            for (y, c.scale, c.shift) |*v, k, s| v.* = silu((v.* - mean) * over * k + s);
        }
        return out;
    }
};

fn silu(x: f32) f32 {
    return x / (1 + @exp(-x));
}

fn dot(noalias a: []const f32, noalias b: []const f32) f32 {
    const L = @Vector(16, f32);
    var acc: [2]L = @splat(@splat(0));
    var i: usize = 0;
    while (i + 32 <= a.len) : (i += 32) inline for (&acc, 0..) |*v, k| {
        v.* = @mulAdd(L, a[i + 16 * k ..][0..16].*, b[i + 16 * k ..][0..16].*, v.*);
    };
    var sum = @reduce(.Add, acc[0] + acc[1]);
    while (i < a.len) : (i += 1) sum += a[i] * b[i];
    return sum;
}

/// w x + b, `w` row by row.
fn dense(y: []f32, w: []const f32, b: []const f32, x: []const f32) void {
    for (y, b, 0..) |*out, bias, r| out.* = bias + dot(w[r * x.len ..][0..x.len], x);
}

/// What a chunk's frames are conditioned on, over a span of frames that reaches past them by the lookahead.
pub const Features = struct {
    /// Each side's stem, [span][stem_dim], or fewer frames when the last one repeats.
    stems: [2][]const f32,
    /// Prosody, words and affect, [span][...].
    rest: []const f32,
    /// The span's frame that the first sampled frame reads.
    first: usize,
    span: usize,
};

/// Held by the one load that compiles: the runtime stages a program in a folder named by its content and removes it
/// with the program, so a pack loaded again must not meet its abandoned load there.
var compiling: std.Io.Mutex = .init;

pub const Ane = struct {
    const Ears = Net(enum { mel, y });
    const Flow = Net(enum { cfg, feat, known, noise, past, y });

    /// `load` leaves `loading` as its last act and `deinit` swaps in `abandoned`: whoever comes second frees.
    const State = enum(u8) { loading, ready, failed, abandoned };

    arena: std.heap.ArenaAllocator,
    state: std.atomic.Value(State) = .init(.loading),
    /// A run failed: MLX serves from the next chunk on, which also makes up the frames this one owed.
    broken: std.atomic.Value(bool) = .init(false),
    ears: Ears,
    flow: Flow,
    whisper: Whisper,
    convs: [2]Conv,
    motion_dim: usize,
    words_dim: usize,

    /// `init`, or null where the programs cannot be written and MLX serves alone. The pack's own defects stay errors:
    /// writing the programs is what checks those tensors at load.
    pub fn start(a: Allocator, host: *const abi.HostAne, pack: *const config.Pack, flow: *const Weights, ears: *const Weights, s: ops.Stream) !?*Ane {
        const had_error = mlx.errorPending();
        return init(a, host, pack, flow, ears, s) catch |err| switch (err) {
            error.MissingWeight, error.BadPackConfig => return err,
            else => {
                log.warn("stella motion: no Neural Engine programs, MLX serves: {s}\n", .{@errorName(err)});
                mlx.dropLatchedErrorUnless(had_error);
                return null;
            },
        };
    }

    /// Writes both programs from the pack's tensors and starts their loading. Before `flow.prepareDepthwise`, which
    /// respaces some of them.
    fn init(a: Allocator, host: *const abi.HostAne, pack: *const config.Pack, flow: *const Weights, ears: *const Weights, s: ops.Stream) !*Ane {
        const self = try a.create(Ane);
        errdefer a.destroy(self);
        self.arena = .init(a);
        errdefer self.arena.deinit();
        self.state = .init(.loading);
        self.broken = .init(false);
        self.whisper.init();
        self.motion_dim = pack.motion_dim;
        self.words_dim = pack.wavlm_dim;
        const keep = self.arena.allocator();
        for (&self.convs, [_][]const u8{ "1", "2" }, [_]usize{ 2, 1 }) |*c, n, stride| {
            var g = ops.Graph.init(a, s);
            defer g.deinit();
            const t: Tensors = .{ .graph = &g, .w = flow, .a = keep };
            c.* = .{
                .in = @intCast(ops.shape(try t.named("audio_stem.conv{s}.weight", .{n}))[2]),
                .stride = stride,
                .w = try t.values("audio_stem.conv{s}.weight", .{n}),
                .b = try t.values("audio_stem.conv{s}.bias", .{n}),
                .scale = try t.values("audio_stem.norm{s}.weight", .{n}),
                .shift = try t.values("audio_stem.norm{s}.bias", .{n}),
            };
        }
        var drafts: [2]Draft = undefined;
        drafts[0] = try .init(a, s, pack, flow, ears, writeEars);
        errdefer drafts[0].deinit(a);
        drafts[1] = try .init(a, s, pack, flow, ears, writeFlow);
        errdefer drafts[1].deinit(a);
        (try std.Thread.spawn(.{}, load, .{ self, host, drafts })).detach();
        return self;
    }

    /// Half a minute the first time on a machine; MLX serves until it is done.
    fn load(self: *Ane, host: *const abi.HostAne, drafts: [2]Draft) void {
        compiling.lockUncancelable(io());
        defer compiling.unlock(io());
        const compiled = self.compile(host, drafts);
        if (self.state.cmpxchgStrong(.loading, if (compiled) .ready else .failed, .acq_rel, .acquire) != null) self.free(compiled);
    }

    /// Both programs or neither, `written` freed.
    fn compile(self: *Ane, host: *const abi.HostAne, written: [2]Draft) bool {
        var drafts = written;
        const a = self.arena.child_allocator;
        defer for (&drafts) |*d| d.deinit(a);
        if (!self.wanted()) return false;
        self.ears = Ears.init(host, "stella-ears", &drafts[0]) catch return false;
        if (self.wanted()) {
            if (Flow.init(host, "stella-flow", &drafts[1])) |flow| {
                self.flow = flow;
                return true;
            } else |_| {}
        }
        self.ears.deinit();
        return false;
    }

    fn wanted(self: *const Ane) bool {
        return self.state.load(.acquire) == .loading;
    }

    pub fn ready(self: *const Ane) bool {
        return self.state.load(.acquire) == .ready and !self.broken.load(.monotonic);
    }

    fn eval(self: *Ane, net: anytype) Error!void {
        errdefer self.broken.store(true, .monotonic);
        try net.eval();
    }

    /// Returns at once even during a compile, which cannot be stopped: the loader then frees everything after it.
    pub fn deinit(self: *Ane) void {
        switch (self.state.swap(.abandoned, .acq_rel)) {
            .loading => {},
            .ready => self.free(true),
            .failed => self.free(false),
            .abandoned => unreachable,
        }
    }

    fn free(self: *Ane, compiled: bool) void {
        if (compiled) {
            self.ears.deinit();
            self.flow.deinit();
        }
        const a = self.arena.child_allocator;
        self.arena.deinit();
        a.destroy(self);
    }

    /// `ears.project` of what `pcm` (`samples` of it) sounds like: [readings][words_dim].
    pub fn hear(self: *Ane, a: Allocator, pcm: []const f32) ![]f32 {
        std.debug.assert(pcm.len == samples);
        const rows = try a.alloc([Whisper.mels]f32, seconds * mel_frames);
        self.whisper.rows(pcm, rows);
        const out = try a.alloc(f32, readings * self.words_dim);
        self.ears.turn.take();
        defer self.ears.turn.leave();
        for (0..seconds) |b| for (0..Whisper.mels) |m| {
            const to = self.ears.row(.mel, b, 0, m);
            for (rows[b * mel_frames ..][0..mel_frames], 0..) |*r, t| to[t] = @floatCast(r[m]);
        };
        try self.eval(&self.ears);
        for (0..self.words_dim) |c| {
            const from = self.ears.row(.y, 0, c, 0);
            for (0..readings) |t| out[t * self.words_dim + c] = from[t];
        }
        return out;
    }

    /// `Flow.stem` of one side's mel, two rows a frame: [frames][stem_dim].
    pub fn stem(self: *const Ane, a: Allocator, mel: []const [frontend.n_mels]f32) ![]f32 {
        return self.convs[1].run(a, try self.convs[0].run(a, std.mem.bytesAsSlice(f32, std.mem.sliceAsBytes(mel))));
    }

    /// `Flow.sample` after `known` (its frames' motion) from `noise` (every frame's), guided by `cfg`: the frames past
    /// `known` in `out`.
    pub fn sample(self: *Ane, f: Features, noise: []const f32, known: []const f32, cfg: f32, out: []f32) Error!void {
        const dim = self.motion_dim;
        const n = noise.len / dim;
        const past = known.len / dim;
        std.debug.assert(n <= frames and out.len == noise.len - known.len);
        const net = &self.flow;
        net.turn.take();
        defer net.turn.leave();
        net.row(.cfg, 0, 0, 0)[0] = @floatCast(cfg);
        for (net.row(.past, 0, 0, 0)[0..frames], 0..) |*v, i| v.* = if (i < past) 1 else 0;
        net.put(.noise, dim, noise);
        net.put(.known, dim, known);
        var at: usize = 0;
        for ([_][]const f32{ f.stems[0], f.stems[1], f.rest }, [_]usize{ stem_dim, stem_dim, f.rest.len / f.span }) |part, width| {
            const last = part.len / width - 1;
            for (0..width) |c| {
                const to = net.row(.feat, 0, at + c, 0);
                for (0..n) |t| to[t] = @floatCast(part[@min(f.first + t, last) * width + c]);
            }
            at += width;
        }
        try self.eval(net);
        for (0..dim) |c| {
            const from = net.row(.y, 0, c, 0) + past;
            for (0..n - past) |t| out[t * dim + c] = from[t];
        }
    }
};

/// A pack file's tensors on the host.
const Tensors = struct {
    graph: *ops.Graph,
    w: *const Weights,
    a: Allocator,

    fn named(t: Tensors, comptime fmt: []const u8, args: anytype) !ops.Array {
        var buf: [96]u8 = undefined;
        return get(t.w, try std.fmt.bufPrint(&buf, fmt, args));
    }

    fn values(t: Tensors, comptime fmt: []const u8, args: anytype) ![]f32 {
        var g = t.graph.scope();
        defer g.deinit();
        const x = try g.contiguous(try g.astype(try t.named(fmt, args), .float32));
        try ops.eval(x);
        return t.a.dupe(f32, (mlx.mlx_array_data_float32(x) orelse return error.MlxFailure)[0..mlx.mlx_array_size(x)]);
    }
};

/// A program not yet compiled.
const Draft = struct {
    text: [:0]const u8,
    weights: mil.Blob,

    fn init(a: Allocator, s: ops.Stream, pack: *const config.Pack, flow: *const Weights, ears: *const Weights, comptime write: anytype) !Draft {
        var g = ops.Graph.init(a, s);
        defer g.deinit();
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        // `program_create` takes `malloc`'d bytes.
        var weights = try mil.Blob.init(std.heap.c_allocator, 0);
        errdefer weights.deinit();
        var b = try mil.Builder.init(a, &weights);
        defer b.deinit();
        const t: Tensors = .{ .graph = &g, .w = flow, .a = arena.allocator() };
        try write(Writer{ .b = &b, .t = t }, Writer{ .b = &b, .t = .{ .graph = &g, .w = ears, .a = arena.allocator() } }, pack);
        return .{ .text = try a.dupeSentinel(u8, try b.finish(), 0), .weights = weights };
    }

    fn deinit(d: *Draft, a: Allocator) void {
        a.free(d.text);
        d.weights.deinit();
    }
};

const Linear = struct { w: Var, b: ?Var = null };

/// Writes a program, reading its weights from a pack file.
const Writer = struct {
    b: *mil.Builder,
    t: Tensors,

    /// A tensor as a constant of shape `dims`, its axes first taken in the order `axes`.
    fn tensor(w: Writer, comptime fmt: []const u8, args: anytype, dims: []const u32, axes: ?[]const c_int) !Var {
        var g = w.t.graph.scope();
        defer g.deinit();
        var x = try w.t.named(fmt, args);
        if (axes) |order| x = try g.transpose(x, order);
        x = try g.contiguous(try g.astype(x, .float16));
        try ops.eval(x);
        const data = mlx.mlx_array_data_float16(x) orelse return error.MlxFailure;
        const n = mlx.mlx_array_size(x);
        if (mil.Shape.of(dims).count() != n) return error.BadPackConfig;
        const e = try w.b.blob.add(.fp16, 2 * n);
        @memcpy(w.b.blob.data(e), std.mem.sliceAsBytes(data[0..n]));
        return w.b.constBlob(dims, e);
    }

    /// One value a channel.
    fn channels(w: Writer, comptime fmt: []const u8, args: anytype) !Var {
        return w.tensor(fmt, args, &.{ 1, dim(try w.t.named(fmt, args), 0), 1, 1 }, null);
    }

    fn linear(w: Writer, comptime fmt: []const u8, args: anytype) !Linear {
        const x = try w.t.named(fmt ++ ".weight", args);
        const out = dim(x, 0);
        return .{
            .w = try w.tensor(fmt ++ ".weight", args, &.{ out, dim(x, 1), 1, 1 }, null),
            .b = try w.tensor(fmt ++ ".bias", args, &.{out}, null),
        };
    }

    fn apply(w: Writer, x: Var, l: Linear) !Var {
        return w.b.conv2d(x, l.w, .{ .bias = l.b });
    }

    fn dim(x: ops.Array, i: usize) u32 {
        return @intCast(ops.shape(x)[i]);
    }

    fn gelu(w: Writer, x: Var) !Var {
        // The engine's own is up to 7 % off near zero.
        const e = try w.b.erf(try w.b.mulS(x, std.math.sqrt1_2));
        return w.b.mul(x, try w.b.addS(try w.b.mulS(e, 0.5), 0.5));
    }

    fn silu(w: Writer, x: Var) !Var {
        const half = try w.b.mulS(try w.b.tanh(try w.b.mulS(x, 0.5)), 0.5);
        return w.b.mul(x, try w.b.addS(half, 0.5));
    }

    /// Layer norm over the channels with weight and bias, for activations whose squares leave fp16: scaled by the
    /// largest value, then normalized twice, so no square is small enough to flush to zero.
    fn wideNorm(w: Writer, x: Var, comptime fmt: []const u8, args: anytype) !Var {
        const b = w.b;
        const centered = try b.sub(x, try b.mean(x, &.{1}));
        const over = try b.inverse(try b.max(try b.abs(centered), &.{1}), 1e-4);
        var y = try b.mul(centered, over);
        var floor = try b.mulS(over, @sqrt(@as(f32, eps)));
        for (0..2) |_| {
            const r = try b.rsqrt(try b.add(try b.mean(try b.mul(y, y), &.{1}), try b.mul(floor, floor)), 1e-7);
            y = try b.mul(y, r);
            floor = try b.mul(floor, r);
        }
        return b.add(try b.mul(y, try w.channels(fmt ++ ".weight", args)), try w.channels(fmt ++ ".bias", args));
    }
};

/// `mel` [5, 1, 128, 100] to `y` [1, words, 1, 65]: `Ears.encode` and `ears.project`.
fn writeEars(flow: Writer, w: Writer, pack: *const config.Pack) !void {
    const b = w.b;
    var in: [1]Var = undefined;
    try b.begin("main", &.{.{ .name = "mel", .shape = .of(&.{ seconds, 1, chunk_rows, mel_frames }) }}, &in);
    var h = in[0];
    for (1..4) |i| {
        const k = ops.shape(try w.t.named("audio_tower.conv2d{d}.weight", .{i}));
        const kernel = try w.tensor("audio_tower.conv2d{d}.weight", .{i}, &.{ @intCast(k[0]), @intCast(k[3]), 3, 3 }, &.{ 0, 3, 1, 2 });
        const bias = try w.tensor("audio_tower.conv2d{d}.bias", .{i}, &.{@intCast(k[0])}, null);
        h = try w.gelu(try b.conv2d(h, kernel, .{ .bias = bias, .stride = 2, .pad = @splat(1) }));
    }
    const out = ops.shape(try w.t.named("audio_tower.conv_out.weight", .{}));
    const width: u32 = @intCast(out[0]);
    h = try b.reshape(h, &.{ seconds, @intCast(out[1]), 1, per_second });
    h = try b.conv2d(h, try w.tensor("audio_tower.conv_out.weight", .{}, &.{ width, @intCast(out[1]), 1, 1 }, null), .{});
    // Positions restart every second.
    const half = width / 2;
    const pos = try w.t.a.alloc(f32, width * per_second);
    for (0..half) |i| for (0..per_second) |p| {
        const at = @as(f64, @floatFromInt(p)) * @exp(-@log(10000.0) / @as(f64, @floatFromInt(half - 1)) * @as(f64, @floatFromInt(i)));
        pos[i * per_second + p] = @floatCast(@sin(at));
        pos[(half + i) * per_second + p] = @floatCast(@cos(at));
    };
    h = try b.add(h, try b.constant(&.{ 1, width, 1, per_second }, pos));
    h = try b.reshape(try b.transpose(try b.reshape(h, &.{ 1, seconds, width, per_second }), &.{ 0, 2, 1, 3 }), &.{ 1, width, 1, readings });

    var layers: u32 = 0;
    while (w.t.named("audio_tower.layers.{d}.fc1.weight", .{layers})) |_| layers += 1 else |_| {}
    const heads = width / 64;
    var words: [2]Var = undefined;
    for (0..layers) |i| {
        const u = try w.wideNorm(h, "audio_tower.layers.{d}.self_attn_layer_norm", .{i});
        var qkv: [3]Var = undefined;
        inline for (&qkv, .{ "q", "k", "v" }) |*x, n|
            x.* = try b.reshape(try w.apply(u, try w.linear("audio_tower.layers.{d}.self_attn." ++ n ++ "_proj", .{i})), &.{ 1, heads, 64, readings });
        const seen = try b.softmax(try b.matmul(try b.mulS(qkv[0], 1.0 / 8.0), qkv[1], true, false), -1);
        const mixed = try b.reshape(try b.matmul(qkv[2], seen, false, true), &.{ 1, width, 1, readings });
        h = try b.add(h, try w.apply(mixed, try w.linear("audio_tower.layers.{d}.self_attn.out_proj", .{i})));
        const up = try w.apply(try w.wideNorm(h, "audio_tower.layers.{d}.final_layer_norm", .{i}), try w.linear("audio_tower.layers.{d}.fc1", .{i}));
        h = try b.add(h, try w.apply(try w.gelu(up), try w.linear("audio_tower.layers.{d}.fc2", .{i})));
        // Speech sounds from the middle, tone from the end.
        inline for (.{ "ph", "em" }, .{ layers / 2, layers }, 0..) |part, after, k| if (i + 1 == after) {
            words[k] = try project(flow, h, part, k * pack.wavlm_dim / 2);
        };
    }
    try b.end(&.{try b.named(try b.concat(&words, 1), "y")});
}

/// One half of `ears.project`, its values from `first` on in the pack's statistics.
fn project(flow: Writer, h: Var, comptime part: []const u8, first: usize) !Var {
    const basis = try flow.t.values("wavlm_pca." ++ part ++ "_basis", .{});
    const width = basis.len / mlx.mlx_array_size(try flow.t.named("wavlm_pca." ++ part ++ "_mean", .{}));
    const in = basis.len / width;
    const mean = (try flow.t.values("wavlm_pca.w_mean", .{}))[first..][0..width];
    const deviation = (try flow.t.values("wavlm_pca.w_std", .{}))[first..][0..width];
    const w = try flow.t.a.alloc(f32, basis.len);
    for (0..width) |o| for (0..in) |i| {
        w[o * in + i] = basis[i * width + o] / deviation[o];
    };
    for (mean, deviation) |*m, d| m.* /= -d;
    const b = flow.b;
    const centered = try b.sub(h, try flow.channels("wavlm_pca." ++ part ++ "_mean", .{}));
    return b.conv2d(centered, try b.constant(&.{ @intCast(width), @intCast(in), 1, 1 }, w), .{ .bias = try b.constant(&.{@intCast(width)}, mean) });
}

/// The conditioning and the six guided midpoint steps. The unguided lane hears nothing, so everything it is modulated
/// by is a constant.
fn writeFlow(w: Writer, _: Writer, pack: *const config.Pack) !void {
    const b = w.b;
    const width = Writer.dim(try w.t.named("x_in.weight", .{}), 0);
    const feat = Writer.dim(try w.t.named("audio_proj.layers.0.weight", .{}), 1);
    var in: [5]Var = undefined;
    try b.begin("main", &.{
        .{ .name = "cfg", .shape = .of(&.{ 1, 1, 1, 1 }) },
        .{ .name = "feat", .shape = .of(&.{ 1, feat, 1, frames }) },
        .{ .name = "known", .shape = .of(&.{ 1, pack.motion_dim, 1, frames }) },
        .{ .name = "noise", .shape = .of(&.{ 1, pack.motion_dim, 1, frames }) },
        .{ .name = "past", .shape = .of(&.{ 1, 1, 1, frames }) },
    }, &in);
    const cfg, const heard, const known, const noise, const past = in;
    const future = try b.addS(try b.mulS(past, -1), 1);
    const cond = try w.apply(try w.silu(try w.apply(heard, try w.linear("audio_proj.layers.0", .{}))), try w.linear("audio_proj.layers.3", .{}));

    const a = w.t.a;
    const deaf = try a.alloc(f32, width);
    const quiet = try w.t.values("audio_proj.layers.0.bias", .{});
    for (quiet) |*v| v.* = silu(v.*);
    dense(deaf, try w.t.values("audio_proj.layers.3.weight", .{}), try w.t.values("audio_proj.layers.3.bias", .{}), quiet);

    var net: Velocity = .{
        .w = w,
        .pack = pack,
        .width = width,
        .cond = cond,
        .deaf = deaf,
        .x_in = try w.linear("x_in", .{}),
        .out = try w.linear("out_proj", .{}),
        .out_norm = .{ try w.channels("out_norm.weight", .{}), try w.channels("out_norm.bias", .{}) },
        .time = undefined,
        .base = undefined,
        .rope = undefined,
        .mask = undefined,
        .blocks = undefined,
        .cfg = cfg,
    };
    inline for (&net.time, .{ "time_mlp.layers.0.weight", "time_mlp.layers.0.bias", "time_mlp.layers.2.weight", "time_mlp.layers.2.bias" }) |*v, n| v.* = try w.t.values(n, .{});
    net.base = try net.lanes(cond, deaf);
    const each = width / pack.heads / 2;
    const turn = try a.alloc(f32, 2 * each * frames);
    for (0..each) |i| for (0..frames) |t| {
        const angle = @as(f64, @floatFromInt(t)) * @exp(-@log(10000.0) * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(each)));
        turn[i * frames + t] = @floatCast(@cos(angle));
        turn[(each + i) * frames + t] = @floatCast(@sin(angle));
    };
    for (&net.rope, 0..) |*v, i| v.* = try b.constant(&.{ 1, 1, each, frames }, turn[i * each * frames ..][0 .. each * frames]);
    const mask = try a.alloc(f32, frames * frames);
    for (mask, 0..) |*v, i| v.* = if (i % frames <= i / frames and i / frames - i % frames < pack.attn_window) 0 else -1e4;
    net.mask = try b.constant(&.{ 1, 1, frames, frames }, mask);
    for (net.blocks[0..pack.layers], 0..) |*block, i| {
        inline for (.{ "ada", "pw", "qkv", "proj", "gate_up", "down" }) |n| @field(block, n) = try w.linear("blocks.{d}." ++ n, .{i});
        block.dw = .{
            .w = try w.tensor("blocks.{d}.dwconv.weight", .{i}, &.{ width, 1, 1, 3 }, null),
            .b = try w.tensor("blocks.{d}.dwconv.bias", .{i}, &.{width}, null),
        };
        block.still = .{ try w.t.values("blocks.{d}.ada.weight", .{i}), try w.t.values("blocks.{d}.ada.bias", .{i}) };
    }

    // Emitted frames follow the straight path from their noise to what they became.
    const held = struct {
        fn held(g: *mil.Builder, x: Var, t: f32, z: Var, y: Var, was: Var, is: Var) !Var {
            const path = try g.add(try g.mulS(z, 1 - t), try g.mulS(y, t));
            return g.add(try g.mul(was, path), try g.mul(is, x));
        }
    }.held;
    var x = noise;
    for (0..steps) |i| {
        const t = @as(f32, @floatFromInt(i)) / steps;
        const mid = t + 0.5 / @as(f32, steps);
        const v0 = try net.at(try held(b, x, t, noise, known, past, future), t);
        const between = try b.add(x, try b.mulS(v0, 0.5 / @as(f32, steps)));
        const v1 = try net.at(try held(b, between, mid, noise, known, past, future), mid);
        x = try b.add(x, try b.mulS(v1, 1.0 / @as(f32, steps)));
    }
    try b.end(&.{try b.named(x, "y")});
}

/// `Flow.velocity` with both guidance lanes as one batch of two.
const Velocity = struct {
    const Block = struct {
        ada: Linear,
        dw: Linear,
        pw: Linear,
        qkv: Linear,
        proj: Linear,
        gate_up: Linear,
        down: Linear,
        /// `ada` again, for the unguided lane.
        still: [2][]const f32,
    };

    w: Writer,
    pack: *const config.Pack,
    width: u32,
    cond: Var,
    /// The conditioning of silence.
    deaf: []const f32,
    x_in: Linear,
    out: Linear,
    out_norm: [2]Var,
    time: [4][]const f32,
    base: Var,
    rope: [2]Var,
    mask: Var,
    blocks: [config.max_layers]Block,
    cfg: Var,

    /// The guided lane's `x` and the unguided lane's `still`, the same in every frame.
    fn lanes(n: *const Velocity, x: Var, still: []const f32) !Var {
        const all = try n.w.t.a.alloc(f32, still.len * frames);
        defer n.w.t.a.free(all);
        for (still, 0..) |v, c| @memset(all[c * frames ..][0..frames], v);
        return n.w.b.concat(&.{ x, try n.w.b.constant(&.{ 1, @intCast(still.len), 1, frames }, all) }, 0);
    }

    fn cut(n: *const Velocity, x: Var, k: usize, size: u32) !Var {
        const from: u32 = @as(u32, @intCast(k)) * size;
        return n.w.b.sliceAxis(x, 1, from, from + size);
    }

    fn at(n: *const Velocity, x: Var, t: f32) !Var {
        const w = n.w;
        const b = w.b;
        const a = w.t.a;
        const c = n.width;

        var waves: [64]f32 = undefined;
        for (0..32) |i| {
            const angle = @exp(-@log(@as(f32, 10000)) * @as(f32, @floatFromInt(i)) / 31) * t * 100;
            waves[i] = @sin(angle);
            waves[32 + i] = @cos(angle);
        }
        const inner = try a.alloc(f32, n.time[1].len);
        dense(inner, n.time[0], n.time[1], &waves);
        for (inner) |*v| v.* = silu(v.*);
        const now = try a.alloc(f32, c);
        dense(now, n.time[2], n.time[3], inner);
        const act = try w.silu(try b.add(n.cond, try b.constant(&.{ 1, c, 1, 1 }, now)));
        for (now, n.deaf) |*v, d| v.* = silu(v.* + d);
        const still = try a.alloc(f32, 9 * c);

        const lifted = try w.apply(x, n.x_in);
        var h = try b.add(try b.concat(&.{ lifted, lifted }, 0), n.base);
        for (n.blocks[0..n.pack.layers], n.pack.dilations[0..n.pack.layers]) |*block, dilation| {
            const mods = try w.apply(act, block.ada);
            dense(still, block.still[0], block.still[1], now);
            var m: [9]Var = undefined;
            for (&m, 0..) |*v, k| v.* = try n.lanes(try n.cut(mods, k, c), still[k * c ..][0..c]);

            var u = try b.conv2d(try n.modulate(h, m[0..2]), block.dw.w, .{ .bias = block.dw.b, .groups = c, .dilation = dilation, .pad = .{ 0, 0, 2 * dilation, 0 } });
            h = try b.add(h, try b.mul(m[2], try w.apply(try w.silu(u), block.pw)));

            const heads = n.pack.heads;
            u = try w.apply(try n.modulate(h, m[3..5]), block.qkv);
            var qkv: [3]Var = undefined;
            for (&qkv, 0..) |*v, k| v.* = try b.reshape(try n.cut(u, k, c), &.{ 2, heads, c / heads, frames });
            const near = try b.matmul(try b.mulS(try n.turned(qkv[0]), 1 / @sqrt(@as(f32, @floatFromInt(c / heads)))), try n.turned(qkv[1]), true, false);
            const seen = try b.softmax(try b.add(near, n.mask), -1);
            h = try b.add(h, try b.mul(m[5], try w.apply(try b.reshape(try b.matmul(qkv[2], seen, false, true), &.{ 2, c, 1, frames }), block.proj)));

            u = try w.apply(try n.modulate(h, m[6..8]), block.gate_up);
            const half = b.shape(u).d[1] / 2;
            h = try b.add(h, try b.mul(m[8], try w.apply(try b.mul(try w.silu(try n.cut(u, 0, half)), try n.cut(u, 1, half)), block.down)));
        }
        const o = try w.apply(try b.add(try b.mul(try b.layerNorm(h, &.{1}, eps), n.out_norm[0]), n.out_norm[1]), n.out);
        const guided = try b.sliceAxis(o, 0, 0, 1);
        const unguided = try b.sliceAxis(o, 0, 1, 2);
        return b.add(unguided, try b.mul(try b.sub(guided, unguided), n.cfg));
    }

    fn modulate(n: *const Velocity, h: Var, m: *const [2]Var) !Var {
        const b = n.w.b;
        return b.add(try b.mul(try b.layerNorm(h, &.{1}, eps), try b.addS(m[0], 1)), m[1]);
    }

    /// Rotary positions on [2, heads, size, frames].
    fn turned(n: *const Velocity, x: Var) !Var {
        const b = n.w.b;
        const half = b.shape(x).d[2] / 2;
        const p = try b.sliceAxis(x, 2, 0, half);
        const q = try b.sliceAxis(x, 2, half, 2 * half);
        return b.concat(&.{
            try b.sub(try b.mul(p, n.rope[0]), try b.mul(q, n.rope[1])),
            try b.add(try b.mul(p, n.rope[1]), try b.mul(q, n.rope[0])),
        }, 2);
    }
};

test "stella ane: turns are taken in the order they were asked for" {
    const Asker = struct {
        fn run(t: *Turn, order: []u8, n: *usize, id: u8) void {
            t.take();
            defer t.leave();
            order[n.*] = id;
            n.* += 1;
        }
    };
    var t: Turn = .{};
    var order: [8]u8 = undefined;
    var n: usize = 0;
    t.take();
    var threads: [8]std.Thread = undefined;
    for (&threads, 0..) |*th, i| {
        th.* = try std.Thread.spawn(.{}, Asker.run, .{ &t, &order, &n, @as(u8, @intCast(i)) });
        // Each asks before the next one starts.
        while (true) {
            t.lock.lockUncancelable(io());
            const asked = t.last;
            t.lock.unlock(io());
            if (asked == i + 2) break;
            std.Thread.yield() catch {};
        }
    }
    t.leave();
    for (threads) |th| th.join();
    try std.testing.expectEqualSlices(u8, &.{ 0, 1, 2, 3, 4, 5, 6, 7 }, &order);
}

/// The tiny pack's weights, on the CPU stream.
const Tiny = struct {
    tmp: std.testing.TmpDir,
    s: ops.Stream,
    pack: config.Pack,
    flow: Weights,
    ears: Weights,

    /// `a` is an arena.
    fn open(a: Allocator) !Tiny {
        const loadWeightsFile = @import("../../sdk/weights/resident.zig").loadWeightsFile;
        const fx = try @import("plugin.zig").aneFixture(a);
        var tmp = std.testing.tmpDir(.{});
        errdefer tmp.cleanup();
        for (fx.files) |f| try tmp.dir.writeFile(std.testing.io, .{ .sub_path = f.name, .data = f.bytes });
        const dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
        var flow = try loadWeightsFile(a, dir, "model.safetensors");
        errdefer flow.deinit();
        var ears = try loadWeightsFile(a, dir, "qwen.safetensors");
        errdefer ears.deinit();
        return .{ .tmp = tmp, .s = mlx.mlx_default_cpu_stream_new(), .pack = try config.parsePack(a, fx.files[0].bytes), .flow = flow, .ears = ears };
    }

    fn close(t: *Tiny) void {
        t.flow.deinit();
        t.ears.deinit();
        _ = mlx.mlx_stream_free(t.s);
        t.tmp.cleanup();
    }
};

/// Whether another thread brings `x` to `value` within about five seconds.
fn reaches(x: *const usize, value: usize) bool {
    for (0..5000) |_| {
        if (@atomicLoad(usize, x, .acquire) == value) return true;
        std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
    }
    return false;
}

/// A Neural Engine that compiles only once `gate` is 1, or after `reaches` gave up on it.
const Gated = struct {
    gate: usize = 0,
    compiles: usize = 0,
    programs: usize = 0,
    gave_up: usize = 0,
    /// Compiles running now, and whether two ever did at once.
    running: usize = 0,
    met: usize = 0,

    fn table(g: *Gated) abi.HostAne {
        var t: abi.HostAne = undefined;
        t.ctx = g;
        t.program_create = create;
        t.program_free = free;
        t.program_io_count = noPorts;
        t.program_compile_seconds = noTime;
        t.program_cache_hit = fresh;
        t.surface_release = noSurface;
        t.request_create = request;
        t.request_free = noRequest;
        return t;
    }

    fn of(ctx: ?*anyopaque) *Gated {
        return @ptrCast(@alignCast(ctx.?));
    }
    fn create(ctx: ?*anyopaque, _: [*:0]const u8, _: [*:0]const u8, weights: ?*anyopaque, _: usize, _: u32, _: ?[*]const u32, _: [*]u8, _: usize) callconv(.c) ?*abi.AneProgram {
        const g = of(ctx);
        std.c.free(weights);
        if (@atomicRmw(usize, &g.running, .Add, 1, .acq_rel) != 0) @atomicStore(usize, &g.met, 1, .release);
        defer _ = @atomicRmw(usize, &g.running, .Sub, 1, .acq_rel);
        _ = @atomicRmw(usize, &g.programs, .Add, 1, .acq_rel);
        _ = @atomicRmw(usize, &g.compiles, .Add, 1, .acq_rel);
        if (!reaches(&g.gate, 1)) @atomicStore(usize, &g.gave_up, 1, .release);
        return @ptrCast(g);
    }
    fn free(ctx: ?*anyopaque, _: ?*abi.AneProgram) callconv(.c) void {
        _ = @atomicRmw(usize, &of(ctx).programs, .Sub, 1, .acq_rel);
    }
    fn request(ctx: ?*anyopaque, _: *abi.AneProgram, _: u32, _: u32, _: [*]const ?*abi.AneSurface, _: u32, _: [*]const ?*abi.AneSurface, _: u32, _: [*]u8, _: usize) callconv(.c) ?*abi.AneRequest {
        return @ptrCast(of(ctx));
    }
    fn noPorts(_: ?*anyopaque, _: *abi.AneProgram, _: u32, _: bool) callconv(.c) u32 {
        return 0;
    }
    fn noTime(_: ?*anyopaque, _: *const abi.AneProgram) callconv(.c) f64 {
        return 0;
    }
    fn fresh(_: ?*anyopaque, _: *const abi.AneProgram) callconv(.c) bool {
        return false;
    }
    fn noSurface(_: ?*anyopaque, _: ?*abi.AneSurface) callconv(.c) void {}
    fn noRequest(_: ?*anyopaque, _: ?*abi.AneRequest) callconv(.c) void {}
};

test "stella ane: an unload does not wait for a compile, and everything is freed during one or after" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var tiny = try Tiny.open(arena.allocator());
    defer tiny.close();
    // Unloaded in the first program's compile, the second is never started.
    for ([_]usize{ 0, 1 }, [_]usize{ 1, 2 }) |gate, compiles| {
        var engine: Gated = .{ .gate = gate };
        const host = engine.table();
        var counted: std.testing.FailingAllocator = .init(std.testing.allocator, .{});
        const self = try Ane.init(counted.allocator(), &host, &tiny.pack, &tiny.flow, &tiny.ears, tiny.s);
        const started = reaches(&engine.compiles, compiles);
        self.deinit();
        const waited = @atomicLoad(usize, &engine.gave_up, .acquire) == 1;
        @atomicStore(usize, &engine.gate, 1, .release);
        try std.testing.expect(reaches(&counted.freed_bytes, counted.allocated_bytes));
        try std.testing.expect(started and !waited);
        try std.testing.expectEqual(compiles, @atomicLoad(usize, &engine.compiles, .acquire));
        try std.testing.expectEqual(@as(usize, 0), @atomicLoad(usize, &engine.programs, .acquire));
    }
}

test "stella ane: a pack loaded again during its abandoned compile waits for it" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var tiny = try Tiny.open(arena.allocator());
    defer tiny.close();
    var engine: Gated = .{};
    const host = engine.table();
    var counted: std.testing.FailingAllocator = .init(std.testing.allocator, .{});
    const a = counted.allocator();
    const first = try Ane.init(a, &host, &tiny.pack, &tiny.flow, &tiny.ears, tiny.s);
    const started = reaches(&engine.compiles, 1);
    first.deinit();
    const again = try Ane.init(a, &host, &tiny.pack, &tiny.flow, &tiny.ears, tiny.s);
    // Long enough for a load that does not wait to start its compile.
    std.Io.sleep(std.testing.io, .fromMilliseconds(100), .awake) catch {};
    @atomicStore(usize, &engine.gate, 1, .release);
    // The first load's ears, then both of the second's.
    const all = reaches(&engine.compiles, 3);
    again.deinit();
    try std.testing.expect(reaches(&counted.freed_bytes, counted.allocated_bytes));
    try std.testing.expect(started and all);
    try std.testing.expectEqual(@as(usize, 0), @atomicLoad(usize, &engine.met, .acquire));
    try std.testing.expectEqual(@as(usize, 0), @atomicLoad(usize, &engine.programs, .acquire));
}

test "stella ane: programs that cannot be written leave the pack to MLX, a pack without a tensor is refused" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var tiny = try Tiny.open(arena.allocator());
    defer tiny.close();
    const a = std.testing.allocator;
    const host: abi.HostAne = undefined; // Never reached.
    try std.testing.expectEqual(@as(?*Ane, null), try Ane.start(std.testing.failing_allocator, &host, &tiny.pack, &tiny.flow, &tiny.ears, tiny.s));

    // MLX refuses to reorder five axes as four, and latches that.
    mlx.dropLatchedErrorUnless(false);
    var g = ops.Graph.init(a, tiny.s);
    defer g.deinit();
    const name = "audio_tower.conv2d1.weight";
    tiny.ears.replace(name, g.escape(try g.reshape(try get(&tiny.ears, name), &.{ 8, 3, 3, 1, 1 })));
    try std.testing.expectError(error.MlxError, Ane.init(a, &host, &tiny.pack, &tiny.flow, &tiny.ears, tiny.s));
    try std.testing.expect(mlx.errorPending());
    mlx.dropLatchedErrorUnless(false);
    try std.testing.expectEqual(@as(?*Ane, null), try Ane.start(a, &host, &tiny.pack, &tiny.flow, &tiny.ears, tiny.s));
    try std.testing.expect(!mlx.errorPending());

    tiny.flow.remove("audio_stem.conv1.bias");
    try std.testing.expectError(error.MissingWeight, Ane.start(a, &host, &tiny.pack, &tiny.flow, &tiny.ears, tiny.s));
}
