//! Phonon on the CPU, in f32 and without MLX: any thread can speak, beside the inference thread and the GPU.
//! The two causal transformers have independent KV histories. Mimi also carries the left edge of each convolution
//! from frame to frame. A `Model` is immutable once loaded; a `Stream` holds everything an utterance writes.
const std = @import("std");
const math = @import("math.zig");
const Mat = math.Mat;
const weights = @import("weights.zig");
const Tokenizer = @import("text.zig").Tokenizer;
const Allocator = std.mem.Allocator;
const Str = []const u8;
const gpa = std.heap.c_allocator;
const conditions = "flow_lm.condition_provider.conditioners.";
const net = "flow_lm.flow_net.";
/// Frames Mimi decodes together after a chunk's first: BLAS packs each weight once for all their rows.
const batch = 4;
/// Rows a transformer takes at once. A longer prompt runs in parts.
const max_rows = 64;
/// Samples per frame.
const hop = 1920;
/// Text tokens per chunk (`Tokenizer.chunk`), and the frames one may take.
const max_text = 200;
fn frames(tokens: usize) usize {
    return (tokens * 25 + 5) / 6 + 25;
}

const Config = struct {
    languages: []const Str = &.{"en"},
    flow_lm: struct {
        d_model: u16,
        attn_dim: ?u16 = null,
        num_kv_heads: ?u8 = null,
        num_layers: u8,
        num_heads: u8,
        n_bins: u32,
        ldim: u16,
        flow_depth: u8,
        flow_type: enum { lsd, drifting, pointwise } = .lsd,
        max_period: f32 = 10000,
        gelu: enum { erf, tanh } = .erf,
    },
    mimi: struct {
        ratios: []const u16,
        dimension: u16,
        transformer_d_model: ?u16 = null,
        n_residual_layers: u8 = 1,
        transformer_num_layers: u8,
        transformer_num_heads: u8,
        transformer_context: u16,
        transformer_max_period: f32 = 10000,
        sample_rate: u32,
        frame_rate: f32,
        gelu: enum { erf, tanh } = .erf,
    },
    conditioners: []const struct {
        name: Str,
        lut: ?struct { possible_values: []const Str, default_value: ?Str = null } = null,
        continuous: ?struct { dim: u16 } = null,
    } = &.{},
    lsd_decode_steps: u8 = 1,
    eos_threshold: f32 = 4,
    fn validate(c: Config) !void {
        const f = c.flow_lm;
        const m = c.mimi;
        const kv = f.num_kv_heads orelse f.num_heads;
        const attn = f.attn_dim orelse f.d_model;
        const dec = m.transformer_d_model orelse m.dimension;
        if (f.d_model == 0 or f.d_model > 1024 or f.num_heads == 0 or attn == 0 or attn > 2048 or attn % (2 * @as(usize, f.num_heads)) != 0 or kv == 0 or f.num_heads % kv != 0 or
            f.num_layers == 0 or f.num_layers > 12 or f.n_bins == 0 or f.n_bins > 256000 or f.ldim == 0 or f.ldim > 256 or f.flow_depth > 16 or (f.flow_type == .lsd and c.lsd_decode_steps != 1) or
            m.transformer_num_heads == 0 or m.dimension == 0 or m.dimension > 1024 or dec == 0 or dec > 1024 or dec % (2 * @as(usize, m.transformer_num_heads)) != 0 or m.n_residual_layers != 1 or
            m.transformer_num_layers > 8 or m.transformer_context < 2 or m.ratios.len > 5 or m.ratios.len == 0 or m.frame_rate != 12.5 or m.sample_rate != 24000) return error.UnsupportedConfig;
        var n: usize = 1920;
        for (m.ratios) |r| {
            if (r < 2 or n % r != 0) return error.UnsupportedConfig;
            n /= r;
        }
    }
};

/// Training and exported tensor names, under one spelling.
fn canonical(a: Allocator, key: Str) error{OutOfMemory}!Str {
    for ([_][2]Str{
        .{ "flow_lm.backbone.", "flow_lm.transformer." },
        .{ "flow_lm.flow.", net },
        .{ "flow_lm.conditioner.", conditions ++ "transcript_in_segment." },
        .{ "flow_lm.speaker_proj_weight", conditions ++ "speaker_wavs.output_proj.weight" },
        .{ "mimi.model.", "mimi." },
    }) |pair| if (std.mem.startsWith(u8, key, pair[0])) return std.mem.concat(a, u8, &.{ pair[1], key[pair[0].len..] });
    return key;
}

/// Copies checked tensors into the model's memory, in the order the CPU reads them.
const Loader = struct {
    a: Allocator,
    /// Freed once the model is loaded.
    temp: Allocator,
    t: *const weights.Tensors,

    fn get(l: Loader, comptime fmt: Str, args: anytype) ?weights.Tensor {
        var buf: [192]u8 = undefined;
        return l.t.map.get(std.fmt.bufPrint(&buf, fmt, args) catch return null);
    }
    fn vec(l: Loader, comptime fmt: Str, args: anytype, len: usize) ![]const f32 {
        const t = l.get(fmt, args) orelse return error.MissingWeight;
        if (t.len() != len) return error.BadWeight;
        return t.read(l.a);
    }
    /// A linear weight `[out, in]`, or a one-tap convolution's `[out, in, 1]`.
    fn mat(l: Loader, comptime fmt: Str, args: anytype, in: usize) !Mat {
        const t = l.get(fmt, args) orelse return error.MissingWeight;
        if (t.rank < 2 or t.shape[1] != in or t.shape[2] != 1) return error.BadWeight;
        return l.reorder(t, 0, 2, 1);
    }
    /// `w[x][y][z]` from `t`, read as an `[x][y · z]` matrix. The arguments name `t`'s axis for z, y and x.
    fn reorder(l: Loader, t: weights.Tensor, comptime z: usize, comptime y: usize, comptime x: usize) !Mat {
        const stride = [3]usize{ t.shape[1] * t.shape[2], t.shape[2], 1 };
        const out = t.shape[y] * t.shape[z];
        const w = try l.a.alloc(f32, t.len());
        for (0..t.shape[x]) |i| for (0..t.shape[y]) |j| for (0..t.shape[z]) |k| {
            w[(i * t.shape[y] + j) * t.shape[z] + k] = t.at(i * stride[x] + j * stride[y] + k * stride[z]);
        };
        return .{ .w = w, .in = t.shape[x], .out = out };
    }
    fn linear(l: Loader, comptime fmt: Str, args: anytype, in: usize) !Linear {
        const m = try l.mat(fmt ++ ".weight", args, in);
        return .{ .m = m, .bias = try l.vec(fmt ++ ".bias", args, m.out) };
    }
    fn norm(l: Loader, comptime fmt: Str, args: anytype, len: usize, eps: f32) !Norm {
        return .{ .scale = try l.vec(fmt ++ ".weight", args, len), .bias = try l.vec(fmt ++ ".bias", args, len), .eps = eps };
    }
};

const Linear = struct {
    m: Mat,
    bias: []const f32,
    fn apply(l: Linear, y: []f32, x: []const f32) void {
        const rows = x.len / l.m.in;
        l.m.mul(y, x);
        math.addRows(y[0 .. rows * l.m.out], l.bias);
    }
};

const Norm = struct {
    scale: []const f32,
    bias: []const f32,
    eps: f32,
    fn apply(n: Norm, y: []f32, x: []const f32) void {
        const d = n.scale.len;
        var i: usize = 0;
        while (i < x.len) : (i += d) {
            const row = y[i..][0..d];
            math.standardize(row, x[i..][0..d], n.eps);
            math.mul(row, n.scale);
            math.add(row, n.bias);
        }
    }
};

const Transformer = struct {
    const Block = struct { norm1: Norm, norm2: Norm, qkv: Mat, out: Mat, up: Mat, down: Mat, scale: ?[2][]const f32 };
    blocks: []const Block,
    d_model: usize,
    heads: usize,
    kv: usize,
    d: usize,
    /// Keys a row attends to, itself included; 0 = all of them.
    context: usize,
    /// Angle per position of each channel pair.
    freqs: []const f32,
    exact_gelu: bool,
    ff: usize,

    const Spec = struct { layers: usize, d_model: usize, attn: usize, heads: usize, kv: usize, context: usize, period: f32, exact_gelu: bool, scaled: bool };
    fn load(l: Loader, comptime prefix: Str, s: Spec) !Transformer {
        const d = s.attn / s.heads;
        const blocks = try l.a.alloc(Block, s.layers);
        var ff: usize = 0;
        for (blocks, 0..) |*b, i| {
            const p = prefix ++ "{d}.";
            const up = try l.mat(p ++ "linear1.weight", .{i}, s.d_model);
            b.* = .{
                .norm1 = try l.norm(p ++ "norm1", .{i}, s.d_model, 1e-5),
                .norm2 = try l.norm(p ++ "norm2", .{i}, s.d_model, 1e-5),
                .qkv = try l.mat(p ++ "self_attn.in_proj.weight", .{i}, s.d_model),
                .out = try l.mat(p ++ "self_attn.out_proj.weight", .{i}, s.attn),
                .up = up,
                .down = try l.mat(p ++ "linear2.weight", .{i}, up.out),
                .scale = if (s.scaled) .{ try l.vec(p ++ "layer_scale_1.scale", .{i}, s.d_model), try l.vec(p ++ "layer_scale_2.scale", .{i}, s.d_model) } else null,
            };
            if (b.qkv.out != (s.heads + 2 * s.kv) * d or b.out.out != s.d_model or b.down.out != s.d_model) return error.BadWeight;
            ff = @max(ff, up.out);
        }
        const freqs = try l.a.alloc(f32, d / 2);
        for (freqs, 0..) |*f, i| f.* = std.math.pow(f32, s.period, -@as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(d / 2)));
        return .{ .blocks = blocks, .d_model = s.d_model, .heads = s.heads, .kv = s.kv, .d = d, .context = s.context, .freqs = freqs, .exact_gelu = s.exact_gelu, .ff = ff };
    }

    /// Keys and values `[layer][kv head][cap][d]`, and the scratch of one pass.
    const Cache = struct {
        k: []f32,
        v: []f32,
        cap: usize,
        /// Rows held, and the position of the next one.
        len: usize = 0,
        pos: usize = 0,
        normed: []f32,
        wide: []f32,
        heads: []f32,
        scores: []f32,
        turns: [][2]f32,
        fn init(a: Allocator, t: *const Transformer, cap: usize) !Cache {
            const n = t.blocks.len * t.kv * cap * t.d;
            return .{
                .cap = cap,
                .k = try a.alloc(f32, n),
                .v = try a.alloc(f32, n),
                .normed = try a.alloc(f32, max_rows * t.d_model),
                .wide = try a.alloc(f32, max_rows * @max(t.ff, (t.heads + 2 * t.kv) * t.d)),
                .heads = try a.alloc(f32, max_rows * @max(t.d_model, t.heads * t.d)),
                .scores = try a.alloc(f32, max_rows * cap),
                .turns = try a.alloc([2]f32, max_rows * t.d / 2),
            };
        }
        /// Moves the last `keep` rows of every head from `src` to the front of this cache.
        fn take(c: *Cache, t: *const Transformer, src: *const Cache, keep: usize) void {
            for (0..t.blocks.len * t.kv) |i| {
                const from = (i * src.cap + src.len - keep) * t.d;
                @memmove(c.k[i * c.cap * t.d ..][0 .. keep * t.d], src.k[from..][0 .. keep * t.d]);
                @memmove(c.v[i * c.cap * t.d ..][0 .. keep * t.d], src.v[from..][0 .. keep * t.d]);
            }
            c.pos = src.pos;
            c.len = keep;
        }
    };

    /// `x[rows][d_model]`, in place.
    fn run(t: *const Transformer, c: *Cache, x: []f32) !void {
        var i: usize = 0;
        while (i < x.len) : (i += max_rows * t.d_model) try t.part(c, x[i..@min(x.len, i + max_rows * t.d_model)]);
    }

    fn part(t: *const Transformer, c: *Cache, x: []f32) !void {
        const rows = x.len / t.d_model;
        if (c.len + rows > c.cap) c.take(t, c, @min(c.len, t.context -| 1));
        if (c.len + rows > c.cap) return error.ContextFull;
        const half = t.d / 2;
        for (0..rows) |r| for (t.freqs, c.turns[r * half ..][0..half]) |f, *turn| {
            const angle = @as(f32, @floatFromInt(c.pos + r)) * f;
            turn.* = .{ @cos(angle), @sin(angle) };
        };
        const normed = c.normed[0..x.len];
        for (t.blocks, 0..) |*b, layer| {
            b.norm1.apply(normed, x);
            b.qkv.mul(c.wide, normed);
            t.attend(c, layer, rows, b.qkv.out);
            b.out.mul(normed, c.heads[0 .. rows * t.heads * t.d]);
            if (b.scale) |s| scaleRows(normed, s[0]);
            math.add(x, normed);

            b.norm2.apply(normed, x);
            const wide = c.wide[0 .. rows * b.up.out];
            b.up.mul(wide, normed);
            if (t.exact_gelu) math.geluErf(wide) else math.geluTanh(wide);
            b.down.mul(normed, wide);
            if (b.scale) |s| scaleRows(normed, s[1]);
            math.add(x, normed);
        }
        c.len += rows;
        c.pos += rows;
    }

    /// `c.wide` holds each row's heads as Q, K, V; the attended values land in `c.heads`.
    fn attend(t: *const Transformer, c: *Cache, layer: usize, rows: usize, width: usize) void {
        const d = t.d;
        for (0..rows) |r| {
            const row = c.wide[r * width ..][0..width];
            for (0..t.heads + t.kv) |h| rotate(row[h * d ..][0..d], c.turns[r * d / 2 ..][0 .. d / 2]);
            for (0..t.kv) |h| {
                const at = ((layer * t.kv + h) * c.cap + c.len + r) * d;
                @memcpy(c.k[at..][0..d], row[(t.heads + h) * d ..][0..d]);
                @memcpy(c.v[at..][0..d], row[(t.heads + t.kv + h) * d ..][0..d]);
            }
        }
        const end = c.len + rows;
        // The oldest key the first row sees. Later rows drop one more each.
        const first = if (t.context == 0) 0 else (c.len + 1) -| t.context;
        const n = end - first;
        for (0..t.heads) |h| {
            const at = ((layer * t.kv + h * t.kv / t.heads) * c.cap + first) * d;
            const scores = c.scores[0 .. rows * n];
            math.product(.{ .rows = rows, .inner = d, .cols = n, .x = c.wide.ptr + h * d, .ldx = width, .w = c.k.ptr + at, .ldw = d, .y = scores.ptr, .ldy = n, .scale = 1 / @sqrt(@as(f32, @floatFromInt(d))), .transposed = true });
            for (0..rows) |r| {
                const row = scores[r * n ..][0..n];
                const hi = c.len + r + 1 - first;
                const lo = if (t.context == 0) 0 else hi -| t.context;
                @memset(row[0..lo], 0);
                @memset(row[hi..], 0);
                math.softmax(row[lo..hi]);
            }
            math.product(.{ .rows = rows, .inner = n, .cols = d, .x = scores.ptr, .ldx = n, .w = c.v.ptr + at, .ldw = d, .y = c.heads.ptr + h * d, .ldy = t.heads * d });
        }
    }
};

/// Phonon pairs adjacent channels.
fn rotate(x: []f32, turns: []const [2]f32) void {
    for (turns, 0..) |t, i| {
        const a = x[2 * i];
        const b = x[2 * i + 1];
        x[2 * i] = a * t[0] - b * t[1];
        x[2 * i + 1] = a * t[1] + b * t[0];
    }
}

fn scaleRows(x: []f32, s: []const f32) void {
    var i: usize = 0;
    while (i < x.len) : (i += s.len) math.mul(x[i..][0..s.len], s);
}

/// The flow head: one step from noise to a latent.
const Flow = struct {
    const Res = struct { norm: Norm, params: Linear, up: Linear, down: Linear };
    cond: Linear,
    in: Linear,
    res: []const Res,
    params: Linear,
    out: Linear,
    time: ?[]const f32,
    residual: bool,

    fn load(l: Loader, c: Config, z: usize) !Flow {
        const cond = try l.linear(net ++ "cond_embed", .{}, z);
        const w = cond.m.out;
        const res = try l.a.alloc(Res, c.flow_lm.flow_depth);
        for (res, 0..) |*r, i| {
            const p = net ++ "res_blocks.{d}.";
            const up = try l.linear(p ++ "mlp.0", .{i}, w);
            r.* = .{ .norm = try l.norm(p ++ "in_ln", .{i}, w, 1e-6), .params = try l.linear(p ++ "adaLN_modulation.1", .{i}, w), .up = up, .down = try l.linear(p ++ "mlp.2", .{i}, up.m.out) };
            if (r.params.m.out != 3 * w or up.m.out != w or r.down.m.out != w) return error.BadWeight;
        }
        const self = Flow{
            .cond = cond,
            .in = try l.linear(net ++ "input_proj", .{}, c.flow_lm.ldim),
            .res = res,
            .params = try l.linear(net ++ "final_layer.adaLN_modulation.1", .{}, w),
            .out = try l.linear(net ++ "final_layer.linear", .{}, w),
            .time = if (c.flow_lm.flow_type == .lsd) try timeEmbedding(l, w) else null,
            .residual = c.flow_lm.flow_type != .drifting,
        };
        if (w > 2048 or self.in.m.out != w or self.params.m.out != 2 * w or self.out.m.out != c.flow_lm.ldim) return error.BadWeight;
        return self;
    }

    fn run(f: *const Flow, latent: []f32, z: []const f32, noise: []const f32) void {
        const w = f.cond.m.out;
        var bufs: [4][2048]f32 = undefined;
        const y = bufs[0][0..w];
        const x = bufs[1][0..w];
        const h = bufs[2][0..w];
        const g = bufs[3][0..w];
        var params: [3 * 2048]f32 = undefined;
        f.cond.apply(y, z);
        if (f.time) |t| math.add(y, t);
        math.silu(y);
        f.in.apply(x, noise);
        for (f.res) |*r| {
            r.params.apply(&params, y);
            r.norm.apply(h, x);
            modulate(h, params[0..w], params[w..][0..w]);
            r.up.apply(g, h);
            math.silu(g);
            r.down.apply(h, g);
            math.mul(h, params[2 * w ..][0..w]);
            math.add(x, h);
        }
        f.params.apply(&params, y);
        math.standardize(h, x, 1e-6);
        modulate(h, params[0..w], params[w..][0..w]);
        f.out.apply(latent, h);
        if (f.residual) math.add(latent, noise);
    }

    fn modulate(x: []f32, shift: []const f32, scale: []const f32) void {
        for (x, shift, scale) |*v, a, b| v.* = a + v.* * (b + 1);
    }

    /// The mean of the embeddings of times 0 and 1, the ends of the single step.
    fn timeEmbedding(l: Loader, w: usize) ![]const f32 {
        const sum = try l.a.alloc(f32, w);
        @memset(sum, 0);
        for (0..2) |i| {
            const p = net ++ "time_embed.{d}.";
            const freqs = try (l.get(p ++ "freqs", .{i}) orelse return error.MissingWeight).read(l.temp);
            const up = try l.linear(p ++ "mlp.0", .{i}, 2 * freqs.len);
            const down = try l.linear(p ++ "mlp.2", .{i}, up.m.out);
            const alpha = try l.vec(p ++ "mlp.3.alpha", .{i}, w);
            if (down.m.out != w) return error.BadWeight;
            const x = try l.temp.alloc(f32, 2 * freqs.len);
            for (freqs, 0..) |f, j| {
                const phase = f * @as(f32, @floatFromInt(i));
                x[j] = @cos(phase);
                x[freqs.len + j] = @sin(phase);
            }
            const h = try l.temp.alloc(f32, up.m.out);
            up.apply(h, x);
            math.silu(h);
            const y = try l.temp.alloc(f32, w);
            down.apply(y, h);
            var square: f32 = 0;
            for (y) |v| square += v * v;
            const rms = @sqrt(square / @as(f32, @floatFromInt(w)) + 1e-5);
            for (sum, y, alpha) |*s, v, k| s.* += 0.5 * v * k / rms;
        }
        return sum;
    }
};

/// Mimi: one latent to one frame of samples.
const Decoder = struct {
    /// A causal convolution, `[taps][in][out]`.
    const Conv = struct {
        w: []const f32,
        bias: []const f32,
        in: usize,
        out: usize,
        fn load(l: Loader, comptime fmt: Str, args: anytype, in: usize) !Conv {
            const t = l.get(fmt ++ ".weight", args) orelse return error.MissingWeight;
            if (t.rank != 3 or t.shape[1] != in) return error.BadWeight;
            const w = try l.reorder(t, 0, 1, 2);
            return .{ .w = w.w, .bias = try l.vec(fmt ++ ".bias", args, t.shape[0]), .in = in, .out = t.shape[0] };
        }
        fn taps(c: Conv) usize {
            return c.w.len / (c.in * c.out);
        }
        fn edge(c: Conv) usize {
            return (c.taps() - 1) * c.in;
        }
        /// `y[rows][out]` from `x[rows][in]`, whose buffer has room for `past` before it. `past` holds the rows
        /// before `x` and takes its last ones.
        fn run(c: Conv, y: []f32, x: []f32, past: []f32) void {
            const all = x.ptr - past.len;
            @memcpy(all[0..past.len], past);
            @memcpy(past, all[x.len..][0..past.len]);
            const rows = x.len / c.in;
            math.fillRows(y[0 .. rows * c.out], c.bias);
            for (0..c.taps()) |t| {
                const m = Mat{ .w = c.w[t * c.in * c.out ..][0 .. c.in * c.out], .in = c.in, .out = c.out };
                m.mulAdd(y, all[t * c.in ..][0..x.len]);
            }
        }
    };
    /// A transposed convolution whose kernel spans two strides, `[in][2 · stride · out]`.
    const Up = struct {
        m: Mat,
        bias: []const f32,
        /// `y[rows · stride][out]`: each row's first half over the last row's second, which `past` carries.
        fn run(u: Up, y: []f32, x: []const f32, past: []f32, wide: []f32) void {
            const rows = x.len / u.m.in;
            u.m.mul(wide, x);
            const half = u.m.out / 2;
            for (0..rows) |r| {
                const now = wide[2 * r * half ..][0..half];
                const before = if (r == 0) past else wide[(2 * r - 1) * half ..][0..half];
                var i: usize = 0;
                while (i < half) : (i += u.bias.len) {
                    for (y[r * half + i ..][0..u.bias.len], now[i..][0..u.bias.len], before[i..][0..u.bias.len], u.bias) |*o, p, q, k| o.* = p + q + k;
                }
            }
            @memcpy(past, wide[(2 * rows - 1) * half ..][0..half]);
        }
    };
    const Stage = struct { up: Up, conv: Conv, down: Linear };
    std_: []const f32,
    mean: []const f32,
    proj: Mat,
    /// Depthwise `[taps][dimension]`, spanning two strides; null = one row a frame.
    spread: ?[]const f32,
    rows: usize,
    in: ?Mat,
    transformer: Transformer,
    out: ?Mat,
    first: Conv,
    stages: []const Stage,
    last: Conv,
    /// Floats carried between frames, in the largest of a convolution's, and in one frame's largest signal and
    /// upsampler product.
    edges: usize,
    pad: usize,
    signal: usize,
    wide: usize,

    fn load(l: Loader, c: Config) !Decoder {
        const m = c.mimi;
        const inner: usize = m.transformer_d_model orelse m.dimension;
        const spread = l.get("mimi.upsample.convtr.convtr.weight", .{});
        const self_rows: usize = if (spread) |s| s.shape[2] / 2 else 1;
        var rows: usize = hop;
        for (m.ratios) |r| rows /= r;
        const proj = try l.mat("mimi.quantizer.output_proj.weight", .{}, c.flow_lm.ldim);
        if (rows != self_rows or rows * batch > max_rows or proj.out != m.dimension) return error.BadWeight;
        if (spread) |s| if (s.shape[0] != m.dimension or s.shape[1] != 1 or s.shape[2] != 2 * rows) return error.BadWeight;
        const in: ?Mat = if (l.get("mimi.decoder_transformer.input_proj.weight", .{}) != null) try l.mat("mimi.decoder_transformer.input_proj.weight", .{}, m.dimension) else null;
        const out: ?Mat = if (l.get("mimi.decoder_transformer.output_proj.0.weight", .{}) != null) try l.mat("mimi.decoder_transformer.output_proj.0.weight", .{}, inner) else null;
        if ((if (in) |p| p.out else m.dimension) != inner) return error.BadWeight;
        const first = try Conv.load(l, "mimi.decoder.model.0.conv", .{}, if (out) |p| p.out else inner);
        const stages = try l.a.alloc(Stage, m.ratios.len);
        var edges = (if (spread != null) rows * m.dimension else 0) + first.edge();
        var pad = first.edge();
        var signal = rows * @max(m.dimension, inner, first.in, first.out);
        var most: usize = 0;
        var width = first.out;
        for (stages, m.ratios, 0..) |*s, stride, i| {
            const t = l.get("mimi.decoder.model.{d}.convtr.weight", .{3 * i + 2}) orelse return error.MissingWeight;
            if (t.rank != 3 or t.shape[0] != width or t.shape[2] != 2 * @as(usize, stride)) return error.BadWeight;
            const wide = try l.reorder(t, 1, 2, 0);
            most = @max(most, rows * wide.out);
            rows *= stride;
            width = t.shape[1];
            const conv = try Conv.load(l, "mimi.decoder.model.{d}.block.1.conv", .{3 * i + 3}, width);
            s.* = .{
                .up = .{ .m = wide, .bias = try l.vec("mimi.decoder.model.{d}.convtr.bias", .{3 * i + 2}, width) },
                .conv = conv,
                .down = try l.linear("mimi.decoder.model.{d}.block.3.conv", .{3 * i + 3}, conv.out),
            };
            if (s.down.m.out != width) return error.BadWeight;
            edges += stride * width + conv.edge();
            pad = @max(pad, conv.edge());
            signal = @max(signal, rows * width);
            most = @max(most, rows * conv.out);
        }
        const last = try Conv.load(l, "mimi.decoder.model.{d}.conv", .{3 * m.ratios.len + 2}, width);
        if (last.out != 1) return error.BadWeight;
        return .{
            .std_ = try l.vec("flow_lm.emb_std", .{}, c.flow_lm.ldim),
            .mean = try l.vec("flow_lm.emb_mean", .{}, c.flow_lm.ldim),
            .proj = proj,
            .spread = if (spread) |s| (try l.reorder(s, 0, 1, 2)).w else null,
            .rows = self_rows,
            .in = in,
            .transformer = try .load(l, "mimi.decoder_transformer.transformer.layers.", .{ .layers = m.transformer_num_layers, .d_model = inner, .attn = inner, .heads = m.transformer_num_heads, .kv = m.transformer_num_heads, .context = m.transformer_context, .period = m.transformer_max_period, .exact_gelu = m.gelu == .erf, .scaled = true }),
            .out = out,
            .first = first,
            .stages = stages,
            .last = last,
            .edges = edges + last.edge(),
            .pad = @max(pad, last.edge()),
            .signal = signal,
            .wide = most,
        };
    }

    const State = struct {
        cache: Transformer.Cache,
        edges: []f32,
        signals: [2][]f32,
        wide: []f32,
        fn init(a: Allocator, d: *const Decoder) !State {
            var s = State{
                .cache = try .init(a, &d.transformer, 2 * d.transformer.context + max_rows),
                .edges = try a.alloc(f32, d.edges),
                .signals = undefined,
                .wide = try a.alloc(f32, batch * d.wide),
            };
            for (&s.signals) |*w| w.* = try a.alloc(f32, d.pad + batch * d.signal);
            s.reset();
            return s;
        }
        fn reset(s: *State) void {
            s.cache.len = 0;
            s.cache.pos = 0;
            @memset(s.edges, 0);
        }
    };

    /// `pcm[n][hop]` from `latents[n][..]`, `n` at most `batch`.
    fn run(d: *const Decoder, s: *State, latents: []const f32, pcm: []f32) !void {
        var x = s.signals[0][d.pad..];
        var y = s.signals[1][d.pad..];
        var edges = s.edges;
        const take = struct {
            fn f(all: *[]f32, n: usize) []f32 {
                defer all.* = all.*[n..];
                return all.*[0..n];
            }
        }.f;
        const n = latents.len / d.proj.in;
        var z: [batch * 256]f32 = undefined;
        for (0..n) |i| for (z[i * d.mean.len ..][0..d.mean.len], latents[i * d.mean.len ..][0..d.mean.len], d.std_, d.mean) |*v, a, b, c| {
            v.* = a * b + c;
        };
        const dim = d.proj.out;
        var rows = n * d.rows;
        if (d.spread) |kernel| {
            d.proj.mul(y, z[0..latents.len]);
            const past = take(&edges, d.rows * dim);
            for (0..n) |i| for (0..d.rows) |r| {
                for (x[(i * d.rows + r) * dim ..][0..dim], past[r * dim ..][0..dim], y[i * dim ..][0..dim], kernel[r * dim ..][0..dim], kernel[(d.rows + r) * dim ..][0..dim]) |*out, *p, v, k0, k1| {
                    out.* = v * k0 + p.*;
                    p.* = v * k1;
                }
            };
        } else d.proj.mul(x, z[0..latents.len]);
        if (d.in) |p| {
            p.mul(y, x[0 .. rows * dim]);
            std.mem.swap([]f32, &x, &y);
        }
        const inner = d.transformer.d_model;
        try d.transformer.run(&s.cache, x[0 .. rows * inner]);
        if (d.out) |p| {
            p.mul(y, x[0 .. rows * inner]);
            std.mem.swap([]f32, &x, &y);
        }
        d.first.run(y, x[0 .. rows * d.first.in], take(&edges, d.first.edge()));
        std.mem.swap([]f32, &x, &y);
        for (d.stages) |*g| {
            const in = x[0 .. rows * g.up.m.in];
            math.elu(in, in);
            g.up.run(y, in, take(&edges, g.up.m.out / 2), s.wide);
            rows *= g.up.m.out / 2 / g.conv.in;
            std.mem.swap([]f32, &x, &y);

            const sum = x[0 .. rows * g.conv.in];
            const act = y[0..sum.len];
            math.elu(act, sum);
            const hidden = s.wide[0 .. rows * g.conv.out];
            g.conv.run(hidden, act, take(&edges, g.conv.edge()));
            math.elu(hidden, hidden);
            math.addRows(sum, g.down.bias);
            g.down.m.mulAdd(sum, hidden);
        }
        const in = x[0 .. rows * d.last.in];
        math.elu(in, in);
        d.last.run(pcm, in, edges);
    }
};

/// A conditioner added to every row: one row per value, already projected to the model's width.
const Condition = struct {
    name: Str,
    values: []const Str,
    default: usize,
    rows: []const f32,

    fn load(l: Loader, c: @typeInfo(@FieldType(Config, "conditioners")).pointer.child, d_model: usize) !Condition {
        if (c.name.len > 64) return error.BadCondition;
        var self = Condition{ .name = c.name, .values = &.{}, .default = 0, .rows = undefined };
        const table: weights.Tensor = if (c.lut) |lut| blk: {
            if (lut.possible_values.len == 0) return error.BadCondition;
            self.values = lut.possible_values;
            if (lut.default_value) |def| for (lut.possible_values, 0..) |v, i| {
                if (std.mem.eql(u8, v, def)) self.default = i;
            };
            const t = l.get(conditions ++ "{s}.embed.weight", .{c.name}) orelse return error.MissingWeight;
            if (t.rank != 2 or t.shape[0] < lut.possible_values.len) return error.BadCondition;
            break :blk t;
        } else if (c.continuous) |cc| blk: {
            if (cc.dim == 0 or cc.dim > 4096 or cc.dim % 2 != 0) return error.BadCondition;
            // Zero duration delta: cos(0) followed by sin(0).
            const zero = try l.temp.alloc(f32, cc.dim);
            @memset(zero[0 .. cc.dim / 2], 1);
            @memset(zero[cc.dim / 2 ..], 0);
            break :blk .{ .shape = .{ 1, cc.dim, 1 }, .rank = 2, .raw = std.mem.sliceAsBytes(zero) };
        } else return error.BadCondition;
        self.rows = try projected(l, table, conditions ++ "{s}.output_proj.weight", .{c.name}, d_model);
        return self;
    }

    fn row(c: *const Condition, voice: Str, d_model: usize) ![]const f32 {
        const target = if (std.mem.eql(u8, c.name, "num_speakers")) "1" else voice;
        const i = if (c.values.len == 0 or isDefault(target)) c.default else for (c.values, 0..) |id, i| {
            if (std.ascii.eqlIgnoreCase(id, target)) break i;
        } else return error.InvalidVoice;
        return c.rows[i * d_model ..][0..d_model];
    }
};

/// `t [n, dim]` through the projection of that name, when the pack has one.
fn projected(l: Loader, t: weights.Tensor, comptime fmt: Str, args: anytype, width: usize) ![]const f32 {
    if (l.get(fmt, args) == null) return if (t.shape[1] == width) t.read(l.a) else error.BadWeight;
    const m = try l.mat(fmt, args, t.shape[1]);
    if (m.out != width) return error.BadWeight;
    const out = try l.a.alloc(f32, t.shape[0] * width);
    m.mul(out, try t.read(l.temp));
    return out;
}

fn isDefault(v: Str) bool {
    return v.len == 0 or std.mem.eql(u8, v, "default");
}

pub const Model = struct {
    arena: std.heap.ArenaAllocator,
    path: Str,
    cfg: Config,
    tok: Tokenizer,
    lm: Transformer,
    flow: Flow,
    decoder: Decoder,
    conditioners: []const Condition,
    /// Text rows, and those that open every prompt.
    embed: []const f32,
    text_sink: []const f32,
    voice_proj: ?Mat,
    voice_sink: []const f32,
    bos: []const f32,
    latent_in: Mat,
    norm: Norm,
    z_proj: ?Mat,
    eos: Linear,
    /// The default voice's keys and values.
    primed: ?Transformer.Cache = null,

    pub fn init(self: *Model, path: Str) !void {
        self.* = undefined;
        self.arena = .init(gpa);
        errdefer self.arena.deinit();
        const a = self.arena.allocator();
        // Pages go straight back to the system, unlike a freed malloc block.
        var temp = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer temp.deinit();
        const io = std.Io.Threaded.global_single_threaded.io();
        var dir = try std.Io.Dir.cwd().openDir(io, path, .{});
        defer dir.close(io);
        const json = try dir.readFileAlloc(io, "config.json", a, .limited(256 * 1024));
        self.path = try a.dupe(u8, path);
        self.cfg = try std.json.parseFromSliceLeaky(Config, a, json, .{ .ignore_unknown_fields = true });
        try self.cfg.validate();
        const f = self.cfg.flow_lm;
        self.tok = try Tokenizer.parse(a, try dir.readFileAlloc(io, "tokenizer.json", a, .limited(8 << 20)), f.n_bins);
        const tensors = try weights.Tensors.open(temp.allocator(), io, dir, "model.safetensors", canonical);
        const l = Loader{ .a = a, .temp = temp.allocator(), .t = &tensors };
        self.lm = try .load(l, "flow_lm.transformer.layers.", .{ .layers = f.num_layers, .d_model = f.d_model, .attn = f.attn_dim orelse f.d_model, .heads = f.num_heads, .kv = f.num_kv_heads orelse f.num_heads, .context = 0, .period = f.max_period, .exact_gelu = f.gelu == .erf, .scaled = false });
        self.norm = try l.norm("flow_lm.out_norm", .{}, f.d_model, 1e-5);
        self.z_proj = if (l.get("flow_lm.z_proj.weight", .{}) != null) try l.mat("flow_lm.z_proj.weight", .{}, f.d_model) else null;
        const z = if (self.z_proj) |p| p.out else f.d_model;
        if (z > 2048) return error.BadWeight;
        self.eos = try l.linear("flow_lm.out_eos", .{}, z);
        self.flow = try .load(l, self.cfg, z);
        self.decoder = try .load(l, self.cfg);
        self.bos = try l.vec("flow_lm.bos_emb", .{}, f.ldim);
        self.latent_in = try l.mat("flow_lm.input_linear.weight", .{}, f.ldim);
        const text = l.get(conditions ++ "transcript_in_segment.embed.weight", .{}) orelse return error.MissingWeight;
        if (text.rank != 2 or text.shape[0] < f.n_bins or self.eos.m.out != 1 or self.latent_in.out != f.d_model) return error.BadWeight;
        self.embed = try projected(l, text, conditions ++ "transcript_in_segment.output_proj.weight", .{}, f.d_model);
        self.text_sink = try sink(l, "transcript_in_segment", f.d_model);
        self.voice_sink = try sink(l, "speaker_wavs", f.d_model);
        const speaker = conditions ++ "speaker_wavs.output_proj.weight";
        self.voice_proj = if (l.get(speaker, .{})) |t| try l.mat(speaker, .{}, t.shape[1]) else null;
        const conditioners = try a.alloc(Condition, self.cfg.conditioners.len);
        for (conditioners, self.cfg.conditioners) |*out, c| out.* = try .load(l, c, f.d_model);
        self.conditioners = conditioners;
        self.primed = null;
        const has_voice = if (dir.access(io, "default-voice.safetensors", .{})) true else |_| false;
        if (self.voice_proj != null or has_voice) {
            const rows = try self.loadVoice(temp.allocator(), "default-voice.safetensors");
            var primed = try Transformer.Cache.init(a, &self.lm, rows.len / f.d_model);
            try self.lm.run(&primed, rows);
            self.primed = primed;
        }
    }

    fn sink(l: Loader, comptime which: Str, d_model: usize) ![]const f32 {
        const t = l.get(conditions ++ which ++ ".sink", .{}) orelse return &.{};
        if (t.rank != 3 or t.shape[0] != 1 or t.shape[1] > 512 or t.shape[2] != d_model) return error.BadWeight;
        return t.read(l.a);
    }

    /// A voice file as prompt rows.
    fn loadVoice(e: *const Model, a: Allocator, rel: Str) ![]f32 {
        const io = std.Io.Threaded.global_single_threaded.io();
        var dir = std.Io.Dir.cwd().openDir(io, e.path, .{}) catch return error.InvalidVoice;
        defer dir.close(io);
        const file = weights.Tensors.open(a, io, dir, rel, null) catch |err| return if (err == error.OutOfMemory) err else error.InvalidVoice;
        const latent = file.map.get("speaker_wavs");
        const t = latent orelse file.map.get("emb") orelse file.map.get("audio_prompt") orelse return error.InvalidVoice;
        const s = switch (t.rank) {
            2 => [2]usize{ t.shape[0], t.shape[1] },
            3 => if (t.shape[0] == 1) [2]usize{ t.shape[1], t.shape[2] } else return error.InvalidVoice,
            else => return error.InvalidVoice,
        };
        const d = e.cfg.flow_lm.d_model;
        const n = if (latent != null) s[1] else s[0];
        if (n < 1 or n > 512) return error.InvalidVoice;
        const out = try a.alloc(f32, e.voice_sink.len + n * d);
        @memcpy(out[0..e.voice_sink.len], e.voice_sink);
        const rows = out[e.voice_sink.len..];
        if (latent == null) {
            if (s[1] != d) return error.InvalidVoice;
            for (rows, 0..) |*v, i| v.* = t.at(i);
        } else {
            // Latents are [channels, frames].
            const p = e.voice_proj orelse return error.InvalidVoice;
            if (s[0] != p.in or p.out != d) return error.InvalidVoice;
            const x = try a.alloc(f32, n * p.in);
            for (0..n) |i| for (0..p.in) |j| {
                x[i * p.in + j] = t.at(j * n + i);
            };
            p.mul(rows, x);
        }
        return out;
    }

    pub fn deinit(e: *Model) void {
        e.arena.deinit();
    }

    /// One utterance, on one thread at a time.
    pub const Stream = struct {
        arena: std.heap.ArenaAllocator,
        cache: Transformer.Cache,
        decoder: Decoder.State,
        /// Rows of the voice, which every chunk starts from.
        voice_rows: usize = 0,
        sum: []f32,
        prompt: []f32,
        latent: [256]f32 = undefined,
        /// Frames decoded by one tick.
        pcm: []f32,
        tokens: []const i32,
        temp: f32,
        prng: std.Random.DefaultPrng,
        tail: usize = 0,
        stop: usize = 0,
        index: usize = 0,

        pub fn init(self: *Stream, e: *const Model, text: Str, voice: Str, temperature: f32, seed: u64) !void {
            var arena = std.heap.ArenaAllocator.init(gpa);
            errdefer arena.deinit();
            const a = arena.allocator();
            const d = e.cfg.flow_lm.d_model;
            var named: ?[]f32 = null;
            if (!isDefault(voice)) {
                if (e.primed != null) {
                    if (voice.len > 96) return error.InvalidVoice;
                    for (voice) |b| if (!std.ascii.isAlphanumeric(b) and b != '_' and b != '-') return error.InvalidVoice;
                    named = try e.loadVoice(a, try std.fmt.allocPrint(a, "voices/{s}.safetensors", .{voice}));
                } else for (e.conditioners) |c| {
                    if (std.mem.eql(u8, c.name, "voice_name")) break;
                } else return error.InvalidVoice;
            }
            const sum = try a.alloc(f32, d);
            @memset(sum, 0);
            for (e.conditioners) |*c| math.add(sum, try c.row(voice, d));
            const tokens = try e.tok.encode(a, text);
            const voice_rows = if (named) |rows| rows.len / d else if (e.primed) |p| p.len else 0;
            const opening = e.text_sink.len / d + max_text + 1;
            self.* = .{
                .arena = undefined,
                .cache = try .init(a, &e.lm, voice_rows + opening + frames(max_text)),
                .decoder = try .init(a, &e.decoder),
                .voice_rows = voice_rows,
                .sum = sum,
                .prompt = try a.alloc(f32, opening * d),
                .pcm = try a.alloc(f32, batch * hop),
                .tokens = tokens,
                .temp = temperature,
                .prng = .init(seed),
            };
            if (named) |rows| try e.lm.run(&self.cache, rows) else if (e.primed) |*p| self.cache.take(&e.lm, p, p.len);
            self.arena = arena;
        }
        pub fn deinit(self: *Stream) void {
            self.arena.deinit();
        }

        /// Speaks a chunk's first frame, or the next `batch`; false after the last.
        pub fn tick(self: *Stream, e: *const Model, sinks: anytype) !bool {
            if (sinks.cancelled()) return error.Cancelled;
            var ids: []const i32 = &.{};
            const width = e.bos.len;
            if (self.index == self.stop) {
                if (self.tokens.len == 0) return false;
                const part = e.tok.chunk(self.tokens);
                ids = self.tokens[0..part.len];
                self.tokens = self.tokens[part.len..];
                self.index = 0;
                self.stop = frames(part.len);
                self.tail = part.tail;
                self.cache.len = self.voice_rows;
                self.cache.pos = self.voice_rows;
                self.decoder.reset();
                @memcpy(self.latent[0..width], e.bos);
            }
            var latents: [batch * 256]f32 = undefined;
            var n: usize = 0;
            while (n < @as(usize, if (ids.len != 0) 1 else batch) and self.index < self.stop) : (n += 1) {
                if (try self.nextLatent(e, ids)) self.stop = @min(self.stop, self.index + self.tail + 1);
                @memcpy(latents[n * width ..][0..width], self.latent[0..width]);
                self.index += 1;
            }
            const pcm = self.pcm[0 .. n * hop];
            try e.decoder.run(&self.decoder, latents[0 .. n * width], pcm);
            for (pcm) |v| if (!std.math.isFinite(v)) return error.BadFrame;
            // Match Gradium's 20 ms raised-cosine fade at each decoder reset.
            if (ids.len != 0) for (pcm[0..480], 0..) |*v, j| {
                v.* *= 0.5 - 0.5 * @cos(std.math.pi * (@as(f32, @floatFromInt(j)) / 480));
            };
            for (0..n) |i| {
                if (i != 0 and sinks.cancelled()) return error.Cancelled;
                try sinks.send(pcm[i * hop ..][0..hop]);
            }
            return self.index < self.stop or self.tokens.len != 0;
        }

        /// Replaces `latent` with the next one. `ids` opens a chunk. True once the text is spoken.
        fn nextLatent(self: *Stream, e: *const Model, ids: []const i32) !bool {
            const d = e.cfg.flow_lm.d_model;
            const latent = self.latent[0..e.bos.len];
            var n: usize = 0;
            if (ids.len != 0) {
                @memcpy(self.prompt[0..e.text_sink.len], e.text_sink);
                n = e.text_sink.len;
                for (ids) |id| {
                    @memcpy(self.prompt[n..][0..d], e.embed[@as(usize, @intCast(id)) * d ..][0..d]);
                    n += d;
                }
            }
            const row = self.prompt[n..][0..d];
            e.latent_in.mul(row, latent);
            math.add(row, self.sum);
            try e.lm.run(&self.cache, self.prompt[0 .. n + d]);

            var bufs: [2][2048]f32 = undefined;
            var z = bufs[0][0..d];
            e.norm.apply(z, row);
            if (e.z_proj) |p| {
                p.mul(&bufs[1], z);
                z = bufs[1][0..p.out];
            }
            var eos: [1]f32 = undefined;
            e.eos.apply(&eos, z);
            var noise: [256]f32 = undefined;
            for (noise[0..latent.len]) |*v| v.* = if (self.temp == 0) 0 else self.prng.random().floatNorm(f32) * @sqrt(self.temp);
            e.flow.run(latent, z, noise[0..latent.len]);
            return eos[0] > e.cfg.eos_threshold;
        }
    };
};
