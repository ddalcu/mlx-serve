//! YuE2-3B (m-a-p/YuE2-3B) — lyrics + style → 48 kHz stereo song (`.audio`, `yue2`).
//!
//! Loads the ahmadw/YuE2-3B-MLX layout (bf16, 8-bit or mixed 4/8-bit): `config.json`,
//! `model.safetensors` (checkpoint names, `time_embedder.fc1/fc2`), `vae.safetensors`
//! (decoder only, weight norm folded, MLX conv layout), `vae_config.json`, `qwen.tiktoken`,
//! `yue2_generation_config.json`. The math follows yue2_infer's native protocol:
//!
//!   style + lyrics → [ABC score, AR, `cot` melody|full] → semantic codec ids (AR, CFG)
//!   → acoustic latents (NAR flow matching, 32 midpoint steps, per context chunk)
//!   → Oobleck VAE decoder (tiled, f32) → WAV.
//!
//! One Qwen3-shaped trunk carries two weight sets per layer (AR for text + codec ids, NAR
//! for the latent canvas); the NAR queries attend over the AR path's K/V of the whole prefix.
//! Sampling runs on the host (the candidate set is 32k ids), seeded per phase.
//! Parity: env-gated `YUE2_*` oracles fed by tests/dump_yue2_fixtures.py.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const log = @import("../../sdk/util/log.zig");
const model_mod = @import("../../sdk/weights/load.zig");
const tok_mod = @import("../../sdk/tokenizer/tokenizer.zig");
const wav_mod = @import("../../sdk/media/wav.zig");
const sse = @import("../../sdk/media/progress.zig");
const ops = @import("../../mlx/ops.zig");
const Graph = ops.Graph;
const scope_mod = @import("../../mlx/scope.zig");
const snake_block = @import("../../sdk/blocks/vae/snake.zig");
const oobleck = @import("../../sdk/blocks/vae/oobleck.zig");
const w8a8 = @import("../../sdk/blocks/dit/w8a8.zig");
const mxfp8 = @import("../../sdk/blocks/linear/mxfp8_cuda.zig");
const fused_rows = @import("../../sdk/blocks/linear/fused_rows.zig");
const fused_act = @import("../../sdk/blocks/mlp/fused_activations.zig");
const add_norm = @import("../../sdk/blocks/norms/add_norm.zig");
const qmatmul = @import("../../sdk/blocks/linear/qmatmul.zig");
const yue2_kernels = @import("kernels.zig");
const Linear = scope_mod.Linear;
const getW = scope_mod.getW;
const linear = scope_mod.linear;
const evalAll = scope_mod.evalAll;

const S = mlx.mlx_stream;
const A = mlx.mlx_array;
const Weights = model_mod.Weights;

pub const SAMPLE_RATE: u32 = 48000;
/// Codec frames per second (one semantic id = 1920 samples).
pub const FRAME_RATE: u32 = 25;
pub const MIN_SECONDS: u32 = 5;
pub const MAX_SECONDS: u32 = 360;
pub const CONTEXT: u32 = 24576;
pub const DEFAULT_STEPS: u32 = 32;
pub const MAX_STEPS: u32 = 100;
pub const MAX_CFG: f32 = 20;

const EOD: u32 = 151643;
const ABC_START: u32 = 151847;
const ABC_END: u32 = 151848;
const MUSIC_START: u32 = 151851;
const MUSIC_END: u32 = 151852;
const CODEC_OFFSET: u32 = 151853;
const CODEC_SIZE: u32 = 32768;
const VOCAB: u32 = 184704;
const LATENT_DIM: c_int = 64;
/// VAE decode tile core, in latent frames. On GPU, f16 convs + f32-internal Snake halves
/// transient memory so 512-frame tiles stay well under 2 GiB while halving halo overhead.
const DECODE_CORE_FRAMES: usize = 256;
const DECODE_CORE_FRAMES_F16: usize = 512;
const ABC_MAX_TOKENS: u32 = 4096;

pub const Cot = enum {
    off,
    melody,
    full,

    pub fn parse(s: []const u8) ?Cot {
        return std.meta.stringToEnum(Cot, s);
    }

    fn instruction(self: Cot) []const u8 {
        return switch (self) {
            .off => "Generate music with codec tokens from the given conditions.",
            .melody => "Generate a melody-only ABC transcription without chord symbols, then generate music with codec tokens from the given conditions.",
            .full => "Generate a chord-annotated ABC transcription, then generate music with codec tokens from the given conditions.",
        };
    }

    /// Classifier-free guidance when the request names none.
    fn guidance(self: Cot) f32 {
        return if (self == .off) 1.01 else 1.0;
    }
};

pub const Sampling = struct {
    temperature: f32 = 1.0,
    top_p: f32 = 0.95,
    top_k: u32 = 100,
    repetition_penalty: f32 = 1.2,
    penalty_window: u32 = 50,
    min_tokens: u32 = 200,
    max_tokens: u32 = 9000,

    fn valid(self: Sampling) bool {
        return std.math.isFinite(self.temperature) and self.temperature >= 0 and self.temperature <= 5 and
            std.math.isFinite(self.top_p) and self.top_p > 0 and self.top_p <= 1 and self.top_k >= 1 and
            std.math.isFinite(self.repetition_penalty) and self.repetition_penalty > 0 and
            self.penalty_window >= 1 and self.penalty_window <= 100 and
            self.min_tokens <= self.max_tokens and self.max_tokens >= 1;
    }
};

const ABC_SAMPLING = Sampling{ .temperature = 0.7, .top_p = 0.9, .top_k = 30, .repetition_penalty = 1.005, .penalty_window = 100, .min_tokens = 32, .max_tokens = ABC_MAX_TOKENS };

/// `yue2_generation_config.json`.
const GenFile = struct {
    abc: Sampling = ABC_SAMPLING,
    semantic: Sampling = .{},
    ode_steps: u32 = DEFAULT_STEPS,
};

pub const Cfg = struct {
    hidden: c_int,
    layers: u32,
    heads: c_int,
    kv_heads: c_int,
    hd: c_int,
    ffn: u32,
    eps: f32,
    rope_theta: f32,
    max_latent_frames: c_int,
};

const ConfigFile = struct {
    hidden_size: c_int,
    num_hidden_layers: u32,
    num_attention_heads: c_int,
    num_key_value_heads: c_int,
    head_dim: c_int,
    intermediate_size: u32,
    vocab_size: u32,
    rms_norm_eps: f32 = 1e-6,
    rope_theta: f32 = 1e6,
    latent_dim: c_int,
    max_latent_frames: c_int,
    timestep_shift: f32 = 1.0,
};

/// A config this engine cannot serve is a NAMED load error, never a mis-shaped forward.
pub fn parseConfig(a: std.mem.Allocator, bytes: []const u8) !Cfg {
    var parsed = std.json.parseFromSlice(ConfigFile, a, bytes, .{ .ignore_unknown_fields = true }) catch return error.Yue2ConfigInvalid;
    defer parsed.deinit();
    const c = parsed.value;
    if (c.vocab_size != VOCAB or c.latent_dim != LATENT_DIM or c.timestep_shift != 1.0) return error.Yue2ConfigUnsupported;
    if (c.hidden_size <= 0 or c.num_hidden_layers == 0 or c.head_dim <= 0 or c.num_key_value_heads <= 0 or
        c.intermediate_size == 0 or c.num_attention_heads <= 0 or @rem(c.num_attention_heads, c.num_key_value_heads) != 0 or c.max_latent_frames <= 0)
        return error.Yue2ConfigInvalid;
    return .{
        .hidden = c.hidden_size,
        .layers = c.num_hidden_layers,
        .heads = c.num_attention_heads,
        .kv_heads = c.num_key_value_heads,
        .hd = c.head_dim,
        .ffn = c.intermediate_size,
        .eps = c.rms_norm_eps,
        .rope_theta = c.rope_theta,
        .max_latent_frames = c.max_latent_frames,
    };
}

const VaeFile = struct {
    decoder_config: struct {
        strides: []const c_int,
        latent_dim: c_int,
        out_channels: c_int = 2,
    },
    sample_rate: u32 = SAMPLE_RATE,
    decode_core_frames: u32 = 1024,
    decode_halo_frames: u32 = 16,
};

/// Samples a decoder turns `frames` latents into: each transposed conv (kernel 2s, padding ceil(s/2))
/// yields L*s + s - 2*ceil(s/2), so odd strides lose a sample per stage.
pub fn decodedLen(strides: []const c_int, frames: usize) usize {
    var n: usize = frames;
    var i = strides.len;
    while (i > 0) {
        i -= 1;
        const s: usize = @intCast(strides[i]);
        n = n * s + s - 2 * ((s + 1) / 2);
    }
    return n;
}

fn hopOf(strides: []const c_int) usize {
    var h: usize = 1;
    for (strides) |s| h *= @intCast(s);
    return h;
}

/// Fixed-length context chunks of codec frames the NAR solves independently.
pub fn chunkSize(prefix_len: usize) usize {
    const room = (@as(usize, CONTEXT) -| prefix_len -| 3) / 2;
    return @min(room, CONTEXT);
}

fn flowTime(step: u32, steps: u32) f32 {
    return 1.0 - @as(f32, @floatFromInt(step)) / @as(f32, @floatFromInt(steps));
}

/// The sigmoid-domain time the model embeds: logit(t) clamped to ±20.
pub fn logitTime(t: f32) f32 {
    if (t <= 0) return -20;
    if (t >= 1) return 20;
    return std.math.clamp(@log(t / (1 - t)), -20, 20);
}

// ════════════════════════════════════════════════════════════════════════
// Prompt protocol
// ════════════════════════════════════════════════════════════════════════

/// The chat-less request text the AR path reads.
pub fn promptText(a: std.mem.Allocator, cot: Cot, style: []const u8, lyrics: []const u8) ![]u8 {
    return std.fmt.allocPrint(a, "{s}\n[Tags]\n{s}\n[Lyrics]\n{s}\n", .{ cot.instruction(), style, lyrics });
}

/// `[EOD] ++ text ++ ABC section ++ MUSIC_START`; with no ABC ids yet the section stays open
/// (`ABC_START` only) for the planning phase to continue.
pub fn assemblePrefix(a: std.mem.Allocator, text_ids: []const u32, cot: Cot, abc: ?[]const u32) ![]u32 {
    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(a);
    try out.append(a, EOD);
    try out.appendSlice(a, text_ids);
    try out.append(a, ABC_START);
    if (cot == .off) {
        try out.appendSlice(a, &.{ ABC_END, MUSIC_START });
    } else if (abc) |ids| {
        try out.appendSlice(a, ids);
        try out.appendSlice(a, &.{ ABC_END, MUSIC_START });
    }
    return out.toOwnedSlice(a);
}

/// The unconditional CFG branch: the instruction alone, with the same score.
pub fn assembleNegative(a: std.mem.Allocator, instruction_ids: []const u32, cot: Cot, abc: []const u32) ![]u32 {
    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(a);
    try out.append(a, EOD);
    try out.appendSlice(a, instruction_ids);
    if (cot != .off) {
        try out.append(a, ABC_START);
        try out.appendSlice(a, abc);
        try out.append(a, ABC_END);
    }
    try out.append(a, MUSIC_START);
    return out.toOwnedSlice(a);
}

// ════════════════════════════════════════════════════════════════════════
// Host sampling
// ════════════════════════════════════════════════════════════════════════

pub const Phase = enum {
    abc,
    semantic,

    fn end(self: Phase) u32 {
        return if (self == .abc) ABC_END else MUSIC_END;
    }
    fn lo(self: Phase) usize {
        return if (self == .abc) 0 else CODEC_OFFSET;
    }
    fn hi(self: Phase) usize {
        return if (self == .abc) EOD else CODEC_OFFSET + CODEC_SIZE;
    }
};

const Cand = struct {
    id: u32,
    v: f32,
    fn before(_: void, a: Cand, b: Cand) bool {
        return if (a.v != b.v) a.v > b.v else a.id < b.id;
    }
};

/// One draw from the reference's `distribution`: only the phase's ids and its end marker are
/// candidates; the rest are -inf and never touched. `scores` is the full-vocab logit row.
pub const Sampler = struct {
    a: std.mem.Allocator,
    prng: std.Random.DefaultPrng,
    top: std.ArrayList(Cand) = .empty,
    keep: std.ArrayList(Cand) = .empty,

    pub fn init(a: std.mem.Allocator, seed: u64) Sampler {
        return .{ .a = a, .prng = std.Random.DefaultPrng.init(seed) };
    }
    pub fn deinit(self: *Sampler) void {
        self.top.deinit(self.a);
        self.keep.deinit(self.a);
    }

    pub fn pick(self: *Sampler, scores: []f32, s: Sampling, history: []const u32, step: u32, phase: Phase, top_p_floor: usize) !u32 {
        const end = phase.end();
        // End marker is off the table until `min_tokens`; the window penalty reads the raw scores.
        if (step < s.min_tokens) scores[end] = -std.math.inf(f32);
        if (s.repetition_penalty != 1.0) penalize(scores, history[history.len -| s.penalty_window..], s.repetition_penalty);
        if (s.temperature == 0) return argmax(scores, phase);
        if (s.temperature != 1) {
            for (phase.lo()..phase.hi()) |i| scores[i] /= s.temperature;
            scores[end] /= s.temperature;
        }

        // Top-k by threshold: ties at the k-th score all survive, like the reference.
        const lo = phase.lo();
        const hi = phase.hi();
        const k: u32 = @intCast(@min(s.top_k, hi - lo + 1));
        self.top.clearRetainingCapacity();
        try self.top.ensureTotalCapacity(self.a, k + 1);
        var worst: f32 = -std.math.inf(f32);
        for (scores[lo..hi], lo..) |v, i| {
            if (self.top.items.len == k and v < worst) continue;
            self.offer(.{ .id = @intCast(i), .v = v }, k);
            if (self.top.items.len == k) worst = self.top.items[k - 1].v;
        }
        self.offer(.{ .id = end, .v = scores[end] }, k);
        const threshold = self.top.items[self.top.items.len - 1].v;

        self.keep.clearRetainingCapacity();
        for (scores[lo..hi], lo..) |v, i| if (v >= threshold) try self.keep.append(self.a, .{ .id = @intCast(i), .v = v });
        if (scores[end] >= threshold) try self.keep.append(self.a, .{ .id = end, .v = scores[end] });
        const c = self.keep.items;
        std.mem.sort(Cand, c, {}, Cand.before);

        // Softmax over the survivors (every other id has probability 0), then nucleus.
        var total: f64 = 0;
        const best = c[0].v;
        for (c) |*x| {
            x.v = @floatCast(@exp(@as(f64, x.v - best)));
            total += x.v;
        }
        var cum: f64 = 0;
        var kept: f64 = 0;
        for (c, 0..) |x, i| {
            const p = x.v / total;
            const removed = s.top_p < 1 and i >= top_p_floor and cum > s.top_p;
            cum += p;
            if (removed) {
                c[i].v = 0;
            } else kept += x.v;
        }
        var r = self.prng.random().float(f64) * kept;
        for (c) |x| {
            if (x.v == 0) continue;
            r -= x.v;
            if (r < 0) return x.id;
        }
        return c[0].id;
    }

    /// Keep the k best candidates, sorted descending.
    fn offer(self: *Sampler, x: Cand, k: u32) void {
        const t = &self.top;
        if (t.items.len == k and !Cand.before({}, x, t.items[k - 1])) return;
        var i = t.items.len;
        if (i == k) i -= 1 else t.appendAssumeCapacity(x);
        while (i > 0 and Cand.before({}, x, t.items[i - 1])) : (i -= 1) t.items[i] = t.items[i - 1];
        t.items[i] = x;
    }
};

fn penalize(scores: []f32, window: []const u32, penalty: f32) void {
    for (window, 0..) |id, i| {
        if (std.mem.indexOfScalar(u32, window[0..i], id) != null) continue;
        var freq: f32 = 0;
        for (window) |o| freq += @floatFromInt(@intFromBool(o == id));
        const alpha = std.math.pow(f32, penalty, freq);
        scores[id] = if (scores[id] < 0) scores[id] * alpha else scores[id] / alpha;
    }
}

fn argmax(scores: []const f32, phase: Phase) u32 {
    var best: u32 = phase.end();
    for (phase.lo()..phase.hi()) |i| {
        if (scores[i] > scores[best] or (scores[i] == scores[best] and i < best)) best = @intCast(i);
    }
    return best;
}

// ════════════════════════════════════════════════════════════════════════
// Weights
// ════════════════════════════════════════════════════════════════════════

/// One of a layer's two weight sets.
const Path = struct {
    ln: A,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    qn: A,
    kn: A,
    mlp_ln: A,
    gate: Linear,
    up: Linear,
    down: Linear,
    /// Load-time fused `q|k|v` and `gate|up` projections (packed or dense), null on CPU fixtures.
    qkv_fused: ?Linear = null,
    gu_fused: ?Linear = null,
    /// NAR W8A8 int8 fused projections (stacked `q|k|v`, interleaved `gate|up` for `forwardSwiglu`).
    qkv_w8: ?w8a8.Weight = null,
    gu_w8: ?w8a8.Weight = null,
    /// NAR MXFP8 copies for the CUDA `--w8a8` route (stacked `q|k|v`, joined `gate|up`, `o`, `down`).
    qkv_mx8: ?mxfp8.Weight = null,
    gu_mx8: ?mxfp8.Weight = null,
    o_mx8: ?mxfp8.Weight = null,
    down_mx8: ?mxfp8.Weight = null,

    fn deinitW8(self: *Path) void {
        inline for (.{ "qkv_mx8", "gu_mx8", "o_mx8", "down_mx8" }) |f| if (@field(self, f)) |*w| {
            w.deinit();
            @field(self, f) = null;
        };
        if (self.qkv_w8) |*w| {
            w.deinit();
            self.qkv_w8 = null;
        }
        if (self.gu_w8) |*w| {
            w.deinit();
            self.gu_w8 = null;
        }
    }
};

const ConvT1 = struct {
    w_poly: A,
    bias: ?A,
    stride: c_int,
    c_out: c_int,
};

const Layer = struct { ar: Path, nar: Path };

/// A layer's K/V for the NAR queries to attend over.
const ArKv = struct { k: A, v: A };

fn resolvePath(w: *const Weights, li: usize, comptime ln: []const u8, comptime attn: []const u8, comptime mlp_ln: []const u8, comptime mlp: []const u8, hidden: u32, q_out: u32, ffn_in: u32) !Path {
    const p = "model.layers.{d}.";
    return .{
        .ln = try getW(w, p ++ ln ++ ".weight", .{li}),
        .q = try linear(w, p ++ attn ++ ".q_proj", .{li}, hidden),
        .k = try linear(w, p ++ attn ++ ".k_proj", .{li}, hidden),
        .v = try linear(w, p ++ attn ++ ".v_proj", .{li}, hidden),
        .o = try linear(w, p ++ attn ++ ".o_proj", .{li}, q_out),
        .qn = try getW(w, p ++ attn ++ ".q_norm.weight", .{li}),
        .kn = try getW(w, p ++ attn ++ ".k_norm.weight", .{li}),
        .mlp_ln = try getW(w, p ++ mlp_ln ++ ".weight", .{li}),
        .gate = try linear(w, p ++ mlp ++ ".gate_proj", .{li}, hidden),
        .up = try linear(w, p ++ mlp ++ ".up_proj", .{li}, hidden),
        .down = try linear(w, p ++ mlp ++ ".down_proj", .{li}, ffn_in),
    };
}

/// The CUDA MXFP8 copy of an affine, bias-free linear the route takes; null keeps `l`.
fn mx8Of(l: ?*const Linear, s: mlx.mlx_stream) !?mxfp8.Weight {
    const lin = l orelse return null;
    const sca = lin.scales orelse return null;
    if (lin.bias != null) return null;
    const n: u32 = @intCast(ops.shape(lin.w)[0]);
    const k: u32 = @intCast(@divExact(ops.shape(lin.w)[1] * 32, @as(c_int, @intCast(lin.bits))));
    if (!mxfp8.eligible(n, k)) return null;
    return try mxfp8.Weight.fromAffine(lin.w, sca, lin.biases, lin.bits, lin.group_size, s);
}

/// Releases the `pg`-owned packed arrays of a fused linear and its row views once an MXFP8 copy replaces them.
fn releasePacked(pg: *Graph, ls: []const *Linear) void {
    for (ls) |l| {
        pg.drop(l.w);
        if (l.scales) |sc| pg.drop(sc);
        if (l.biases.ctx != null) pg.drop(l.biases);
        l.* = .{ .w = .{ .ctx = null } };
    }
}

/// `l` over the last axis of `x`: W8A8 int8 on NAX, `qmatmulBits` on GPU, stock `qmm` on CPU.
fn project(parent: *Graph, l: *const Linear, x: A) !A {
    var g = parent.scope();
    defer g.deinit();
    const y = if (l.w8) |q|
        try g.adopt(try w8a8.forward(x, q, g.s))
    else if (l.scales) |sca| blk: {
        if (mlx.streamIsGpu(g.s)) {
            break :blk try g.adopt(try qmatmul.qmatmulBits(x, l.w, sca, l.biases, l.bits, l.group_size, .affine, g.s));
        }
        break :blk try g.qmm(x, l.w, sca, l.biases, @intCast(l.group_size), @intCast(l.bits));
    } else try g.matmul(x, if (l.transposed) l.w else try g.transpose(l.w, &.{ 1, 0 }));
    return parent.keep(if (l.bias) |b| try g.add(y, b) else y);
}

// ════════════════════════════════════════════════════════════════════════
// Engine
// ════════════════════════════════════════════════════════════════════════

const KV_CHUNK: usize = 512;

fn kvRoundUp(n: usize) usize {
    return ((@max(n, 1) + KV_CHUNK - 1) / KV_CHUNK) * KV_CHUNK;
}

/// Per-layer K/V buffers for one AR sequence, written in place (single-owned so MLX donates buffers).
const Kv = struct {
    g: Graph,
    cfg: Cfg,
    ks: []A,
    vs: []A,
    cap: c_int,
    len: c_int = 0,

    fn init(parent: *Graph, cfg: Cfg, cap: usize) !Kv {
        return initOn(parent.a, parent.s, cfg, cap);
    }

    fn initOn(a: std.mem.Allocator, s: S, cfg: Cfg, cap: usize) !Kv {
        const ks = try a.alloc(A, cfg.layers);
        errdefer a.free(ks);
        const vs = try a.alloc(A, cfg.layers);
        errdefer a.free(vs);
        var g = Graph.init(a, s);
        errdefer g.deinit();
        const cap_i: c_int = @intCast(@max(cap, 1));
        const shape = [_]c_int{ 1, cfg.kv_heads, cap_i, cfg.hd };
        for (ks, vs) |*k, *v| {
            k.* = try g.zeros(&shape, .bfloat16);
            v.* = try g.zeros(&shape, .bfloat16);
        }
        return .{ .g = g, .cfg = cfg, .ks = ks, .vs = vs, .cap = cap_i };
    }

    fn deinit(self: *Kv) void {
        self.g.deinit();
        self.g.a.free(self.ks);
        self.g.a.free(self.vs);
    }

    /// Grow the backing buffers in KV_CHUNK multiples when `len + extra > cap`.
    fn ensure(self: *Kv, extra: c_int) !void {
        if (self.len + extra <= self.cap) return;
        const need: usize = @intCast(self.len + extra);
        const doubled: usize = @intCast(self.cap * 2);
        const new_cap: c_int = @intCast(kvRoundUp(@max(need, doubled)));
        const add_len = new_cap - self.cap;
        const pad_shape = [_]c_int{ 1, self.cfg.kv_heads, add_len, self.cfg.hd };
        const z = try self.g.zeros(&pad_shape, .bfloat16);
        defer self.g.drop(z);
        for (self.ks, self.vs) |*k, *v| {
            const nk = try self.g.concat(&.{ k.*, z }, 2);
            self.g.drop(k.*);
            k.* = nk;
            const nv = try self.g.concat(&.{ v.*, z }, 2);
            self.g.drop(v.*);
            v.* = nv;
        }
        self.cap = new_cap;
    }

    /// Write [1,KV,T,hd] at `len`; the old buffer is released so the update donates in place.
    fn write(self: *Kv, buf: *A, new: A) !void {
        const sh = ops.shape(buf.*);
        const t = ops.shape(new)[2];
        const o = try self.g.sliceUpdate(buf.*, new, &.{ 0, 0, self.len, 0 }, &.{ sh[0], sh[1], self.len + t, sh[3] });
        self.g.drop(buf.*);
        buf.* = o;
    }
};

pub const Request = struct {
    style: []const u8,
    lyrics: []const u8,
    cot: Cot = .full,
    /// An external ABC score replaces the planning phase (cot melody|full).
    abc: ?[]const u8 = null,
    seed: u64 = 831001,
    cfg_scale: ?f32 = null,
    steps: ?u32 = null,
    /// Longest song, in codec frames (25 per second); the model may stop earlier.
    max_frames: u32 = 9000,
};

pub const Song = struct {
    wav: []u8,
    /// The score the song was rendered from (owned), null for cot=off.
    abc: ?[]u8,
};

pub const Engine = struct {
    allocator: std.mem.Allocator,
    s: S,
    cfg: Cfg,
    gen: GenFile,
    vae_parsed: std.json.Parsed(VaeFile),
    w: Weights,
    vw: Weights,
    tok: tok_mod.Tokenizer,
    layers: []Layer,
    embed: A,
    norm: A,
    lm_head: Linear,
    llm2vae: Linear,
    vae2llm: Linear,
    time_fc1: Linear,
    time_fc2: Linear,
    pos_embed: A,
    /// Load-time GPU fast-path state (null/empty on CPU fixtures so CPU tests stay bit-identical to legacy).
    prep_g: ?Graph = null,
    use_gpu_fast: bool = false,
    has_w8a8: bool = false,
    vae_f16: bool = false,
    inv_freq: A = .{},
    eps_arr: A = .{},
    time_freqs: A = .{},
    neg_inf_1: A = .{},
    abc_mask_ninf: A = .{},
    lm_head_abc: ?Linear = null,
    lm_head_sem: ?Linear = null,
    vae_conv_t1: []?ConvT1 = &.{},
    vae_pw: std.StringHashMapUnmanaged(A) = .empty,
    vae_snake_f32: std.StringHashMapUnmanaged(A) = .empty,

    pub fn load(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) !*Engine {
        const self = try allocator.create(Engine);
        errdefer allocator.destroy(self);
        self.* = .{
            .allocator = allocator,
            .s = mlx.mlx_default_gpu_stream_new(),
            .cfg = undefined,
            .gen = .{},
            .vae_parsed = undefined,
            .w = undefined,
            .vw = undefined,
            .tok = undefined,
            .layers = &.{},
            .embed = .{},
            .norm = .{},
            .lm_head = undefined,
            .llm2vae = undefined,
            .vae2llm = undefined,
            .time_fc1 = undefined,
            .time_fc2 = undefined,
            .pos_embed = .{},
        };

        const cfg_bytes = try readFile(io, allocator, model_dir, "config.json");
        defer allocator.free(cfg_bytes);
        self.cfg = try parseConfig(allocator, cfg_bytes);

        if (readFile(io, allocator, model_dir, "yue2_generation_config.json")) |gb| {
            defer allocator.free(gb);
            const p = std.json.parseFromSlice(GenFile, allocator, gb, .{ .ignore_unknown_fields = true }) catch return error.Yue2ConfigInvalid;
            defer p.deinit();
            self.gen = p.value;
            if (!self.gen.abc.valid() or !self.gen.semantic.valid() or self.gen.ode_steps < 1) return error.Yue2ConfigInvalid;
        } else |_| {}

        const vae_bytes = try readFile(io, allocator, model_dir, "vae_config.json");
        defer allocator.free(vae_bytes);
        self.vae_parsed = std.json.parseFromSlice(VaeFile, allocator, vae_bytes, .{ .ignore_unknown_fields = true }) catch return error.Yue2ConfigInvalid;
        errdefer self.vae_parsed.deinit();
        const vd = self.vae_parsed.value.decoder_config;
        if (vd.latent_dim != LATENT_DIM or vd.strides.len == 0 or self.vae_parsed.value.sample_rate != SAMPLE_RATE or
            hopOf(vd.strides) != SAMPLE_RATE / FRAME_RATE or self.vae_parsed.value.decode_core_frames == 0)
            return error.Yue2ConfigUnsupported;

        self.vw = try model_mod.loadWeightsFile(allocator, model_dir, "vae.safetensors");
        errdefer self.vw.deinit();
        self.w = try model_mod.loadWeightsFile(allocator, model_dir, "model.safetensors");
        errdefer self.w.deinit();
        try evalAll(&self.vw);
        try evalAll(&self.w);

        const tok_path = try std.fmt.allocPrint(allocator, "{s}/qwen.tiktoken", .{model_dir});
        defer allocator.free(tok_path);
        self.tok = try tok_mod.loadTiktoken(io, allocator, tok_path);
        errdefer self.tok.deinit();

        self.layers = try allocator.alloc(Layer, self.cfg.layers);
        errdefer {
            self.deinitFast();
            allocator.free(self.layers);
        }
        if (mlx.streamIsGpu(self.s) and w8a8.w8a8State().enabled and w8a8.nax()) {
            const converted = try self.w.w8.convert(allocator, &self.w.map, .{ .base = "model.layers.0.nar_self_attn.q_proj", .in_features = @intCast(self.cfg.hidden) }, self.s);
            self.has_w8a8 = converted > 0;
        }
        try self.resolve();
        try self.prepareFast();
        log.info("[yue2] engine ready ({d} + {d} tensors, {d} layers x2 paths, vae {d} stages, w8a8={s})\n", .{
            self.w.count(),
            self.vw.count(),
            self.cfg.layers,
            vd.strides.len,
            if (self.has_w8a8) "on" else "off",
        });
        return self;
    }

    fn deinitFast(self: *Engine) void {
        for (self.layers) |*l| {
            l.ar.deinitW8();
            l.nar.deinitW8();
        }
        if (self.vae_conv_t1.len > 0) {
            self.allocator.free(self.vae_conv_t1);
            self.vae_conv_t1 = &.{};
        }
        var it = self.vae_snake_f32.keyIterator();
        while (it.next()) |k| self.allocator.free(k.*);
        self.vae_snake_f32.deinit(self.allocator);
        var pit = self.vae_pw.keyIterator();
        while (pit.next()) |k| self.allocator.free(k.*);
        self.vae_pw.deinit(self.allocator);
        if (self.prep_g) |*pg| {
            pg.deinit();
            self.prep_g = null;
        }
    }

    pub fn deinit(self: *Engine) void {
        self.deinitFast();
        self.allocator.free(self.layers);
        self.tok.deinit();
        self.w.deinit();
        self.vw.deinit();
        self.vae_parsed.deinit();
        self.allocator.destroy(self);
    }

    fn resolve(self: *Engine) !void {
        const w = &self.w;
        const c = self.cfg;
        const hidden: u32 = @intCast(c.hidden);
        const q_out: u32 = @intCast(c.heads * c.hd);
        for (self.layers, 0..) |*l, i| {
            l.ar = try resolvePath(w, i, "input_layernorm", "self_attn", "post_attention_layernorm", "mlp", hidden, q_out, c.ffn);
            l.nar = try resolvePath(w, i, "nar_input_layernorm", "nar_self_attn", "nar_pre_mlp_layernorm", "nar_mlp", hidden, q_out, c.ffn);
        }
        self.embed = try getW(w, "model.embed_tokens.weight", .{});
        self.norm = try getW(w, "model.norm.weight", .{});
        self.lm_head = try linear(w, "lm_head", .{}, hidden);
        self.llm2vae = try linear(w, "llm2vae", .{}, hidden);
        self.vae2llm = try linear(w, "vae2llm", .{}, LATENT_DIM);
        self.time_fc1 = try linear(w, "time_embedder.fc1", .{}, TIME_FREQ);
        self.time_fc2 = try linear(w, "time_embedder.fc2", .{}, hidden);
        self.pos_embed = try getW(w, "latent_pos_embed.pe", .{});
    }

    /// Remove and free a tensor from `self.w.map` once a fused/transposed replacement owns its bytes.
    fn dropMapKey(self: *Engine, key: []const u8) void {
        if (self.w.map.fetchRemove(key)) |kv| {
            _ = mlx.mlx_array_free(kv.value);
            self.allocator.free(kv.key);
        }
    }

    fn dropLinearKeys(self: *Engine, comptime fmt: []const u8, args: anytype) !void {
        var buf: [160]u8 = undefined;
        self.dropMapKey(try std.fmt.bufPrint(&buf, fmt ++ ".weight", args));
        self.dropMapKey(try std.fmt.bufPrint(&buf, fmt ++ ".scales", args));
        self.dropMapKey(try std.fmt.bufPrint(&buf, fmt ++ ".biases", args));
    }

    fn dropW8Key(self: *Engine, comptime fmt: []const u8, args: anytype) !void {
        var buf: [160]u8 = undefined;
        const key = try std.fmt.bufPrint(&buf, fmt, args);
        if (self.w.w8.map.fetchRemove(key)) |kv| {
            var val = kv.value;
            val.deinit();
            self.allocator.free(kv.key);
        }
    }

    /// Pre-transpose a standalone dense `[out, in]` weight to `[in, out]` once at load.
    fn preTransposeDense(self: *Engine, pg: *Graph, l: *Linear, comptime fmt: []const u8, args: anytype) !void {
        if (l.w8 != null or l.scales != null or l.transposed) return;
        const wt = try pg.contiguous(try pg.transpose(l.w, &.{ 1, 0 }));
        try ops.eval(wt);
        l.w = wt;
        l.transposed = true;
        var buf: [160]u8 = undefined;
        self.dropMapKey(try std.fmt.bufPrint(&buf, fmt ++ ".weight", args));
    }

    /// Fuse sibling projections (`q|k|v` or `gate|up`) into one Linear in `pg` and release originals.
    fn fuseSiblings(self: *Engine, pg: *Graph, parts: []const *Linear, comptime keys: []const []const u8, li: usize) !?Linear {
        for (parts) |p| if (p.w8 != null or p.bias != null) return null;
        const quantized = parts[0].scales != null;
        for (parts[1..]) |p| if ((p.scales != null) != quantized) return null;
        if (quantized) {
            for (parts[1..]) |p| if (p.bits != parts[0].bits or p.group_size != parts[0].group_size) return null;
            var w_arr: [3]A = undefined;
            var s_arr: [3]A = undefined;
            var b_arr: [3]A = undefined;
            var ptrs: [3][3]*A = undefined;
            for (parts, 0..) |p, idx| {
                w_arr[idx] = p.w;
                s_arr[idx] = p.scales.?;
                b_arr[idx] = p.biases;
                ptrs[idx] = .{ &w_arr[idx], &s_arr[idx], &b_arr[idx] };
            }
            const fused = (try fused_rows.fuseRowGroup(ptrs[0..parts.len], pg.s)) orelse return null;
            const fw = try pg.adopt(fused.w);
            const fs = try pg.adopt(fused.s);
            const fb: A = if (fused.b.ctx != null) try pg.adopt(fused.b) else .{};
            for (parts, 0..) |p, idx| {
                p.w = try pg.adopt(w_arr[idx]);
                p.scales = try pg.adopt(s_arr[idx]);
                if (b_arr[idx].ctx != null) p.biases = try pg.adopt(b_arr[idx]);
            }
            inline for (keys) |k| try self.dropLinearKeys("model.layers.{d}." ++ k, .{li});
            return .{ .w = fw, .scales = fs, .biases = fb, .bits = parts[0].bits, .group_size = parts[0].group_size };
        }
        // Dense bf16 sibling concat + pre-transpose into [in, sum(out)].
        var ws: [3]A = undefined;
        for (parts, 0..) |p, idx| ws[idx] = p.w;
        const cat = try pg.concat(ws[0..parts.len], 0);
        const wt = try pg.contiguous(try pg.transpose(cat, &.{ 1, 0 }));
        try ops.eval(wt);
        pg.drop(cat);
        return .{ .w = wt, .transposed = true };
    }

    /// Zero-copy row slice `[start..stop)` of `lm_head` (affine-quantized or dense).
    fn sliceHead(pg: *Graph, head: *const Linear, start: c_int, stop: c_int) !Linear {
        var out = head.*;
        out.w = try pg.sliceAxis(head.w, 0, start, stop);
        if (head.scales) |sc| {
            out.scales = try pg.sliceAxis(sc, 0, start, stop);
            out.biases = try pg.sliceAxis(head.biases, 0, start, stop);
        }
        if (head.bias) |b| out.bias = try pg.sliceAxis(b, 0, start, stop);
        return out;
    }

    /// Load-time GPU preparation (Metal or CUDA): fuse QKV & gate|up, fuse W8A8 NAR weights, slice lm_head per
    /// phase, precompute RoPE inv_freq & time freqs, repack VAE ConvT1 weights (Metal) & f32 Snake params.
    fn prepareFast(self: *Engine) !void {
        if (!mlx.streamOnGpuDevice(self.s)) return;
        self.use_gpu_fast = true;
        self.prep_g = Graph.init(self.allocator, self.s);
        const pg = &self.prep_g.?;

        if (self.cfg.hd == 128) self.inv_freq = try pg.adopt(try yue2_kernels.makeInvFreq(self.cfg.rope_theta, self.s));
        self.eps_arr = try pg.scalar(self.cfg.eps, .float32);
        var freqs: [TIME_FREQ / 2]f32 = undefined;
        for (&freqs, 0..) |*f, i| f.* = @exp(-@log(@as(f32, 10000)) * @as(f32, @floatFromInt(i)) / (TIME_FREQ / 2));
        self.time_freqs = try pg.fromSlice(f32, &freqs, &.{ 1, TIME_FREQ / 2 });
        const ninf = [_]f32{-std.math.inf(f32)};
        self.neg_inf_1 = try pg.fromSlice(f32, &ninf, &.{1});
        var abc_mask: [ABC_END - EOD]f32 = @splat(-std.math.inf(f32));
        self.abc_mask_ninf = try pg.fromSlice(f32, &abc_mask, &.{@intCast(ABC_END - EOD)});
        try ops.eval(self.time_freqs);
        try ops.eval(self.neg_inf_1);
        try ops.eval(self.abc_mask_ninf);

        // Zero-copy phase views of lm_head: semantic only needs 32,769 / 184,704 rows (17.7%)!
        self.lm_head_abc = try sliceHead(pg, &self.lm_head, 0, @intCast(ABC_END + 1));
        self.lm_head_sem = try sliceHead(pg, &self.lm_head, @intCast(MUSIC_END), @intCast(CODEC_OFFSET + CODEC_SIZE));

        // Pre-transpose small standalone dense linears once at load.
        try self.preTransposeDense(pg, &self.llm2vae, "llm2vae", .{});
        try self.preTransposeDense(pg, &self.vae2llm, "vae2llm", .{});
        try self.preTransposeDense(pg, &self.time_fc1, "time_embedder.fc1", .{});
        try self.preTransposeDense(pg, &self.time_fc2, "time_embedder.fc2", .{});

        for (self.layers, 0..) |*l, i| {
            // AR path: fuse q|k|v and gate|up, pre-transpose dense o/down.
            l.ar.qkv_fused = try self.fuseSiblings(pg, &.{ &l.ar.q, &l.ar.k, &l.ar.v }, &.{ "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj" }, i);
            l.ar.gu_fused = try self.fuseSiblings(pg, &.{ &l.ar.gate, &l.ar.up }, &.{ "mlp.gate_proj", "mlp.up_proj" }, i);
            try self.preTransposeDense(pg, &l.ar.o, "model.layers.{d}.self_attn.o_proj", .{i});
            try self.preTransposeDense(pg, &l.ar.down, "model.layers.{d}.mlp.down_proj", .{i});

            // NAR path: fuse W8A8 q|k|v (stacked) + gate|up (interleaved for SwiGLU), or packed/dense fallback.
            if (l.nar.q.w8 != null and l.nar.k.w8 != null and l.nar.v.w8 != null) {
                l.nar.qkv_w8 = try w8a8.Weight.concat(&.{ l.nar.q.w8.?, l.nar.k.w8.?, l.nar.v.w8.? }, self.s);
                l.nar.q.w8 = null;
                l.nar.k.w8 = null;
                l.nar.v.w8 = null;
                try self.dropW8Key("model.layers.{d}.nar_self_attn.q_proj", .{i});
                try self.dropW8Key("model.layers.{d}.nar_self_attn.k_proj", .{i});
                try self.dropW8Key("model.layers.{d}.nar_self_attn.v_proj", .{i});
            } else {
                l.nar.qkv_fused = try self.fuseSiblings(pg, &.{ &l.nar.q, &l.nar.k, &l.nar.v }, &.{ "nar_self_attn.q_proj", "nar_self_attn.k_proj", "nar_self_attn.v_proj" }, i);
            }
            if (l.nar.gate.w8 != null and l.nar.up.w8 != null) {
                l.nar.gu_w8 = try w8a8.Weight.interleave(l.nar.gate.w8.?, l.nar.up.w8.?, self.s);
                l.nar.gate.w8 = null;
                l.nar.up.w8 = null;
                try self.dropW8Key("model.layers.{d}.nar_mlp.gate_proj", .{i});
                try self.dropW8Key("model.layers.{d}.nar_mlp.up_proj", .{i});
            } else {
                l.nar.gu_fused = try self.fuseSiblings(pg, &.{ &l.nar.gate, &l.nar.up }, &.{ "nar_mlp.gate_proj", "nar_mlp.up_proj" }, i);
            }
            try self.preTransposeDense(pg, &l.nar.o, "model.layers.{d}.nar_self_attn.o_proj", .{i});
            try self.preTransposeDense(pg, &l.nar.down, "model.layers.{d}.nar_mlp.down_proj", .{i});
            // The fast path reads only the MXFP8 copies: each releases the packed arrays it replaces.
            if (mxfp8.enabled()) {
                if (try mx8Of(if (l.nar.qkv_fused) |*f| f else null, self.s)) |m| {
                    l.nar.qkv_mx8 = m;
                    releasePacked(pg, &.{ &l.nar.qkv_fused.?, &l.nar.q, &l.nar.k, &l.nar.v });
                    l.nar.qkv_fused = null;
                }
                if (try mx8Of(if (l.nar.gu_fused) |*f| f else null, self.s)) |m| {
                    l.nar.gu_mx8 = m;
                    releasePacked(pg, &.{ &l.nar.gu_fused.?, &l.nar.gate, &l.nar.up });
                    l.nar.gu_fused = null;
                }
                if (try mx8Of(&l.nar.o, self.s)) |m| {
                    l.nar.o_mx8 = m;
                    try self.dropLinearKeys("model.layers.{d}.nar_self_attn.o_proj", .{i});
                    l.nar.o = .{ .w = .{ .ctx = null } };
                }
                if (try mx8Of(&l.nar.down, self.s)) |m| {
                    l.nar.down_mx8 = m;
                    try self.dropLinearKeys("model.layers.{d}.nar_mlp.down_proj", .{i});
                    l.nar.down = .{ .w = .{ .ctx = null } };
                }
            }
        }

        // Oobleck VAE: pre-cast Snake alpha/beta to f32, cast conv weights/biases to f16 (2.7x faster,
        // 2.2x smaller transient, cos=0.999997 vs f32), and repack ConvT1 & k=1 pointwise weights.
        self.vae_f16 = true;
        var vit = self.vw.map.iterator();
        while (vit.next()) |e| {
            const key = e.key_ptr.*;
            if (std.mem.endsWith(u8, key, ".alpha") or std.mem.endsWith(u8, key, ".beta")) {
                const f32_arr = if (ops.dtype(e.value_ptr.*) == .float32) e.value_ptr.* else blk: {
                    const c = try pg.astype(e.value_ptr.*, .float32);
                    try ops.eval(c);
                    break :blk c;
                };
                try self.vae_snake_f32.put(self.allocator, try self.allocator.dupe(u8, key), f32_arr);
            } else if (ops.dtype(e.value_ptr.*) == .float32) {
                var f16_arr = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(f16_arr);
                try mlx.check(mlx.mlx_astype(&f16_arr, e.value_ptr.*, .float16, self.s));
                try mlx.check(mlx.mlx_array_eval(f16_arr));
                _ = mlx.mlx_array_free(e.value_ptr.*);
                e.value_ptr.* = f16_arr;
            }
        }
        const strides = self.vae_parsed.value.decoder_config.strides;
        self.vae_conv_t1 = try self.allocator.alloc(?ConvT1, strides.len);
        @memset(self.vae_conv_t1, null);
        for (0..strides.len) |bi| {
            const stride = strides[strides.len - 1 - bi];
            const li = bi + 1;
            const w = self.vaeW("layers.{d}.layers.1.weight", .{li}) catch continue;
            const sh = ops.shape(w);
            if (mlx.streamIsGpu(self.s) and sh.len == 3 and sh[1] == 2 * stride and sh[0] > 0 and @rem(sh[0], 4) == 0) {
                const w_poly = try pg.adopt(try oobleck.repackConvT1Weight(w, self.s));
                var bbuf: [160]u8 = undefined;
                const bias = self.vw.get(try std.fmt.bufPrint(&bbuf, "layers.{d}.layers.1.bias", .{li}));
                self.vae_conv_t1[bi] = .{ .w_poly = w_poly, .bias = bias, .stride = stride, .c_out = sh[0] };
            }
            // Pre-transpose k=1 pointwise conv weights [C_out, 1, C_in] -> [C_in, C_out] for fast GEMM.
            inline for (.{ 2, 3, 4 }) |u| {
                var kbuf: [160]u8 = undefined;
                const key = try std.fmt.bufPrint(&kbuf, "layers.{d}.layers.{d}.layers.3.weight", .{ li, u });
                if (self.vw.get(key)) |pw| {
                    const psh = ops.shape(pw);
                    if (psh.len == 3 and psh[1] == 1) {
                        const w2 = try pg.reshape(pw, &.{ psh[0], psh[2] });
                        const wt = try pg.contiguous(try pg.transpose(w2, &.{ 1, 0 }));
                        try ops.eval(wt);
                        try self.vae_pw.put(self.allocator, try self.allocator.dupe(u8, key), wt);
                    }
                }
            }
        }
    }

    // ── tokenizer ────────────────────────────────────────────────────────

    /// The text ids of a request (owned), checked against the context before any forward.
    pub fn textIds(self: *const Engine, a: std.mem.Allocator, text: []const u8) ![]u32 {
        return self.tok.encode(a, text);
    }

    /// Can a request with this text hold `max_frames` of song (and its score) inside the context?
    pub fn fits(self: *const Engine, a: std.mem.Allocator, req: Request) !bool {
        const text = try promptText(a, req.cot, req.style, req.lyrics);
        defer a.free(text);
        const ids = try self.textIds(a, text);
        defer a.free(ids);
        const abc_room: usize = if (req.cot == .off) 0 else if (req.abc) |s| s.len else ABC_MAX_TOKENS;
        return ids.len + 4 + abc_room + req.max_frames <= CONTEXT;
    }

    // ── AR path ──────────────────────────────────────────────────────────

    fn addNormPair(self: *const Engine, g: *Graph, h: A, delta: A, norm_w: A) !struct { sum: A, normed: A } {
        if (self.use_gpu_fast and self.eps_arr.ctx != null) {
            if (try add_norm.addNorm(h, delta, norm_w, self.eps_arr, g.s)) |r| {
                const sum = try g.adopt(r.h);
                const normed = try g.adopt(r.normed);
                return .{ .sum = sum, .normed = normed };
            }
        }
        const sum = try g.add(h, delta);
        return .{ .sum = sum, .normed = try g.rmsNorm(sum, norm_w, self.cfg.eps) };
    }

    fn qkvNormed(self: *const Engine, g: *Graph, p: *const Path, h: A, offsets: ?A, offset: c_int) !struct { q: A, k: A, v: A } {
        const c = self.cfg;
        if (self.use_gpu_fast) {
            const qkv_y: ?A = if (p.qkv_w8) |*q8|
                try g.adopt(try w8a8.forward(h, q8, g.s))
            else if (p.qkv_mx8) |*m8|
                try g.adopt(try mxfp8.forward(h, m8, g.s))
            else if (p.qkv_fused) |*qf|
                try project(g, qf, h)
            else
                null;
            if (qkv_y) |y| {
                if (self.inv_freq.ctx != null) {
                    const offs = offsets orelse try g.fromSlice(i32, &.{offset}, &.{1});
                    if (try yue2_kernels.qkvRope(y, p.qn, p.kn, self.inv_freq, offs, c.heads, c.kv_heads, c.eps, g.s)) |r| {
                        return .{ .q = try g.adopt(r.q), .k = try g.adopt(r.k), .v = try g.adopt(r.v) };
                    }
                }
                const q_dim = c.heads * c.hd;
                const kv_dim = c.kv_heads * c.hd;
                const q = try g.rmsNorm(try g.splitHeads(try g.sliceAxis(y, 2, 0, q_dim), c.heads, c.hd), p.qn, c.eps);
                const k = try g.rmsNorm(try g.splitHeads(try g.sliceAxis(y, 2, q_dim, q_dim + kv_dim), c.kv_heads, c.hd), p.kn, c.eps);
                const v = try g.splitHeads(try g.sliceAxis(y, 2, q_dim + kv_dim, q_dim + 2 * kv_dim), c.kv_heads, c.hd);
                return .{
                    .q = if (offsets) |offs| try g.ropeEach(q, c.hd, c.rope_theta, offs) else try g.rope(q, c.hd, c.rope_theta, offset),
                    .k = if (offsets) |offs| try g.ropeEach(k, c.hd, c.rope_theta, offs) else try g.rope(k, c.hd, c.rope_theta, offset),
                    .v = v,
                };
            }
        }
        const q = try g.rmsNorm(try g.splitHeads(try project(g, &p.q, h), c.heads, c.hd), p.qn, c.eps);
        const k = try g.rmsNorm(try g.splitHeads(try project(g, &p.k, h), c.kv_heads, c.hd), p.kn, c.eps);
        return .{
            .q = if (offsets) |offs| try g.ropeEach(q, c.hd, c.rope_theta, offs) else try g.rope(q, c.hd, c.rope_theta, offset),
            .k = if (offsets) |offs| try g.ropeEach(k, c.hd, c.rope_theta, offs) else try g.rope(k, c.hd, c.rope_theta, offset),
            .v = try g.splitHeads(try project(g, &p.v, h), c.kv_heads, c.hd),
        };
    }

    fn mlpForward(self: *const Engine, g: *Graph, p: *const Path, m: A) !A {
        if (self.use_gpu_fast) {
            if (p.gu_w8) |*gu8| {
                const act = try g.adopt(try w8a8.forwardSwiglu(m, gu8, g.s));
                return downProject(g, p, act);
            }
            const both_opt: ?A = if (p.gu_mx8) |*m8| try g.adopt(try mxfp8.forward(m, m8, g.s)) else if (p.gu_fused) |*guf| try project(g, guf, m) else null;
            if (both_opt) |both| {
                const act = if (try fused_act.swigluJoined(g.s, both)) |y|
                    try g.adopt(y)
                else blk: {
                    const ffn: c_int = @intCast(self.cfg.ffn);
                    const ga = try g.sliceAxis(both, 2, 0, ffn);
                    const up = try g.sliceAxis(both, 2, ffn, 2 * ffn);
                    break :blk try g.mul(try g.silu(ga), up);
                };
                return downProject(g, p, act);
            }
        }
        const gu = try g.mul(try g.silu(try project(g, &p.gate, m)), try project(g, &p.up, m));
        return project(g, &p.down, gu);
    }

    fn downProject(g: *Graph, p: *const Path, act: A) !A {
        if (p.down_mx8) |*m8| return g.adopt(try mxfp8.forward(act, m8, g.s));
        return project(g, &p.down, act);
    }

    /// `x + o(attn_flat)` → fused norm → SwiGLU MLP → residual (+ optional fused next norm).
    fn finishFlat(self: *const Engine, parent: *Graph, p: *const Path, x: A, attn_flat: A, next_ln: ?A) !struct { x: A, normed: ?A } {
        var g = parent.scope();
        defer g.deinit();
        const o_out = if (p.o_mx8) |*m8| try g.adopt(try mxfp8.forward(attn_flat, m8, g.s)) else try project(&g, &p.o, attn_flat);
        const mid = try self.addNormPair(&g, x, o_out, p.mlp_ln);
        const down_out = try self.mlpForward(&g, p, mid.normed);
        if (next_ln) |nln| {
            const end = try self.addNormPair(&g, mid.sum, down_out, nln);
            return .{ .x = try parent.keep(end.sum), .normed = try parent.keep(end.normed) };
        }
        return .{ .x = try parent.keep(try g.add(mid.sum, down_out)), .normed = null };
    }

    fn scale(self: *const Engine) f32 {
        return 1.0 / @sqrt(@as(f32, @floatFromInt(self.cfg.hd)));
    }

    fn embedIds(self: *const Engine, parent: *Graph, ids: []const u32) !A {
        var g = parent.scope();
        defer g.deinit();
        const i32s = try g.a.alloc(i32, ids.len);
        defer g.a.free(i32s);
        for (ids, i32s) |id, *o| o.* = @intCast(id);
        const rows = try g.take(self.embed, try g.fromSlice(i32, i32s, &.{@intCast(ids.len)}), 0);
        return parent.keep(try g.reshape(rows, &.{ 1, @intCast(ids.len), self.cfg.hidden }));
    }

    /// Run AR layers on embedded `x_in [1, T, hidden]`, updating `kv`, and optionally projecting `head`.
    fn arTrunk(self: *Engine, parent: *Graph, x_in: A, kv: *Kv, head: ?*const Linear) !A {
        var g0 = parent.scope();
        defer g0.deinit();
        const t: c_int = ops.shape(x_in)[1];
        try kv.ensure(t);
        const prefill = t > 1;
        const offsets: ?A = if (self.use_gpu_fast and self.inv_freq.ctx != null)
            try g0.fromSlice(i32, &.{kv.len}, &.{1})
        else
            null;
        var x = try g0.keep(x_in);
        var normed: ?A = null;
        for (self.layers, 0..) |*l, li| {
            var g = g0.scope();
            defer g.deinit();
            const h = normed orelse try g.rmsNorm(x, l.ar.ln, self.cfg.eps);
            const r = try self.qkvNormed(&g, &l.ar, h, offsets, kv.len);
            try kv.write(&kv.ks[li], r.k);
            try kv.write(&kv.vs[li], r.v);
            const kview = try g.sliceAxis(kv.ks[li], 2, 0, kv.len + t);
            const vview = try g.sliceAxis(kv.vs[li], 2, 0, kv.len + t);
            const attn = try g.sdpa(r.q, kview, vview, self.scale(), if (prefill) .causal else .none);
            const attn_flat = if (t == 1)
                try g.reshape(attn, &.{ 1, 1, self.cfg.heads * self.cfg.hd })
            else
                try g.mergeHeads(attn);
            const next_ln: ?A = if (li + 1 < self.layers.len) self.layers[li + 1].ar.ln else if (head != null and t == 1) self.norm else null;
            const res = try self.finishFlat(&g0, &l.ar, x, attn_flat, next_ln);
            g0.drop(x);
            if (normed) |n| g0.drop(n);
            x = res.x;
            normed = res.normed;
            if (!self.use_gpu_fast and prefill) try ops.eval(x);
        }
        kv.len += t;
        const lm = head orelse return parent.keep(x);
        const last = if (t == 1 and normed != null)
            normed.?
        else
            try g0.rmsNorm(try g0.sliceAxis(x, 1, t - 1, t), self.norm, self.cfg.eps);
        const logits = try project(&g0, lm, last);
        const v_out = ops.shape(logits)[2];
        return parent.keep(try g0.reshape(logits, &.{v_out}));
    }

    /// Append `ids` to `kv` and return the last position's full-vocab logits [V] (bf16, lazy).
    fn arForward(self: *Engine, parent: *Graph, ids: []const u32, kv: *Kv) !A {
        var g = parent.scope();
        defer g.deinit();
        const x = try self.embedIds(&g, ids);
        return parent.keep(try self.arTrunk(&g, x, kv, &self.lm_head));
    }

    /// Append `ids` to `kv` without running `lm_head` (e.g. appending `MUSIC_END` before NAR).
    fn arAppendNoHead(self: *Engine, parent: *Graph, ids: []const u32, kv: *Kv) !void {
        var g = parent.scope();
        defer g.deinit();
        const x = try self.embedIds(&g, ids);
        _ = try self.arTrunk(&g, x, kv, null);
    }

    /// Batched `B=2` CFG decode step for one lazy token `[1]` i32: reads all 28 layers + `lm_head`
    /// ONCE for both branches (`cond` and `uncond`), returning combined logits `[V_slice]`.
    fn arForwardBatchedCfg(self: *Engine, parent: *Graph, tok: A, kvs: [2]*Kv, cfg_scale: f32, head: *const Linear) !A {
        var g0 = parent.scope();
        defer g0.deinit();
        try kvs[0].ensure(1);
        try kvs[1].ensure(1);
        const row1 = try g0.reshape(try g0.take(self.embed, tok, 0), &.{ 1, 1, self.cfg.hidden });
        var x = try g0.concat(&.{ row1, row1 }, 0); // [2, 1, hidden]
        const offsets = try g0.fromSlice(i32, &.{ kvs[0].len, kvs[1].len }, &.{2});
        var normed: ?A = null;
        for (self.layers, 0..) |*l, li| {
            var g = g0.scope();
            defer g.deinit();
            const h = normed orelse try g.rmsNorm(x, l.ar.ln, self.cfg.eps);
            const r = try self.qkvNormed(&g, &l.ar, h, offsets, 0);
            var attns: [2]A = undefined;
            inline for (0..2) |bi| {
                const b: c_int = @intCast(bi);
                const qb = try g.sliceAxis(r.q, 0, b, b + 1);
                const kb = try g.sliceAxis(r.k, 0, b, b + 1);
                const vb = try g.sliceAxis(r.v, 0, b, b + 1);
                try kvs[bi].write(&kvs[bi].ks[li], kb);
                try kvs[bi].write(&kvs[bi].vs[li], vb);
                const kv_k = try g.sliceAxis(kvs[bi].ks[li], 2, 0, kvs[bi].len + 1);
                const kv_v = try g.sliceAxis(kvs[bi].vs[li], 2, 0, kvs[bi].len + 1);
                attns[bi] = try g.sdpa(qb, kv_k, kv_v, self.scale(), .none);
            }
            const attn = try g.concat(&attns, 0);
            const attn_flat = try g.reshape(attn, &.{ 2, 1, self.cfg.heads * self.cfg.hd });
            const next_ln: A = if (li + 1 < self.layers.len) self.layers[li + 1].ar.ln else self.norm;
            const res = try self.finishFlat(&g0, &l.ar, x, attn_flat, next_ln);
            g0.drop(x);
            if (normed) |n| g0.drop(n);
            x = res.x;
            normed = res.normed;
        }
        kvs[0].len += 1;
        kvs[1].len += 1;
        const last = normed orelse try g0.rmsNorm(x, self.norm, self.cfg.eps);
        const both = try project(&g0, head, last); // [2, 1, V_slice]
        const v_out = ops.shape(both)[2];
        const cond = try g0.reshape(try g0.sliceAxis(both, 0, 0, 1), &.{v_out});
        const uncond = try g0.reshape(try g0.sliceAxis(both, 0, 1, 2), &.{v_out});
        return parent.keep(try g0.add(uncond, try g0.mulScalar(try g0.sub(cond, uncond), cfg_scale)));
    }

    const PhaseHead = struct {
        head: *const Linear,
        v_len: c_int,
        base_id: i32,
        end_local: c_int,
    };

    fn phaseHead(self: *const Engine, phase: Phase) PhaseHead {
        return switch (phase) {
            .semantic => .{
                .head = if (self.lm_head_sem) |*h| h else &self.lm_head,
                .v_len = if (self.lm_head_sem != null) @intCast(CODEC_SIZE + 1) else @intCast(VOCAB),
                .base_id = if (self.lm_head_sem != null) @intCast(MUSIC_END) else 0,
                .end_local = if (self.lm_head_sem != null) 0 else @intCast(MUSIC_END),
            },
            .abc => .{
                .head = if (self.lm_head_abc) |*h| h else &self.lm_head,
                .v_len = if (self.lm_head_abc != null) @intCast(ABC_END + 1) else @intCast(VOCAB),
                .base_id = 0,
                .end_local = @intCast(ABC_END),
            },
        };
    }

    /// Lazy GPU top-k + repetition penalty + nucleus draw on the sliced phase logits `[v_len]`.
    /// Uses `std.Random.DefaultPrng` (matching `Sampler.pick`'s exact PRNG & distribution) and a
    /// chunked shortlist (`sqrt(V/k)`) instead of sorting the full vocab, keeping sampling inside
    /// the GPU stream so step N+1 can launch via `mlx_async_eval` with zero CPU-GPU bubble.
    fn gpuSample(
        self: *const Engine,
        parent: *Graph,
        logits: A,
        ph: PhaseHead,
        phase: Phase,
        s: Sampling,
        hist_gpu: A,
        step: u32,
        prng: *std.Random.DefaultPrng,
        top_p_floor: usize,
    ) !struct { global_tok: A, next_hist: A } {
        var g = parent.scope();
        defer g.deinit();
        // One draw per token whichever arm samples, so a seed draws the same song where the kernel declines.
        const u_draw: f32 = if (s.temperature > 0) @floatCast(prng.random().float(f64)) else 0.0;
        // Fast path: single-dispatch exact Metal radix top-k + rep-penalty + nucleus draw.
        if (s.penalty_window <= 128 and s.top_k <= 128) {
            if (try yue2_kernels.sample(logits, hist_gpu, .{
                .inv_temp = if (s.temperature > 0) 1.0 / s.temperature else 0.0,
                .rep_pen = if (step > 0) s.repetition_penalty else 1.0,
                .top_p = s.top_p,
                .u_draw = u_draw,
                .top_k = @intCast(@min(s.top_k, @as(u32, @intCast(ph.v_len)))),
                .top_p_floor = @intCast(top_p_floor),
                .slot = @intCast(step % s.penalty_window),
                .end_local = ph.end_local,
                .mask_end = step < s.min_tokens,
                .abc_lo = if (phase == .abc) @intCast(EOD) else 0,
                .abc_hi = if (phase == .abc) @intCast(ABC_END) else 0,
                .base_id = ph.base_id,
            }, g.s)) |out| {
                return .{ .global_tok = try parent.adopt(out.global_tok), .next_hist = try parent.adopt(out.next_hist) };
            }
        }
        var scores = try g.astype(logits, .float32);
        if (phase == .abc) {
            scores = try g.sliceUpdate(scores, self.abc_mask_ninf, &.{@intCast(EOD)}, &.{@intCast(ABC_END)});
        }
        if (step < s.min_tokens) {
            scores = try g.sliceUpdate(scores, self.neg_inf_1, &.{ph.end_local}, &.{ph.end_local + 1});
        }
        if (s.repetition_penalty != 1.0 and step > 0) {
            const w: c_int = @intCast(s.penalty_window);
            var padded = try g.concat(&.{ scores, self.neg_inf_1 }, 0);
            const h_col = try g.reshape(hist_gpu, &.{ w, 1 });
            const h_row = try g.reshape(hist_gpu, &.{ 1, w });
            const freq = try g.astype(try g.sum(try g.equal(h_col, h_row), 1, false), .float32);
            const alpha = try g.call(mlx.mlx_power, .{ try g.scalar(s.repetition_penalty, .float32), freq });
            const vals = try g.take(padded, hist_gpu, 0);
            const pen = try g.where(try g.less(vals, try g.scalar(0, .float32)), try g.mul(vals, alpha), try g.div(vals, alpha));
            padded = try g.call(mlx.mlx_put_along_axis, .{ padded, hist_gpu, pen, @as(c_int, 0) });
            scores = try g.sliceAxis(padded, 0, 0, ph.v_len);
        }

        const local_tok: A = if (s.temperature == 0)
            try g.reshape(try g.astype(try g.argmax(scores, 0, false), .int32), &.{1})
        else blk: {
            if (s.temperature != 1.0) scores = try g.mulScalar(scores, 1.0 / s.temperature);
            const v_u: usize = @intCast(ph.v_len);
            const k: usize = @min(s.top_k, v_u);
            const k_i: c_int = @intCast(k);

            // Chunked shortlist: pick top-k chunk maxima, then sort only k * chunk candidates.
            const bal = @sqrt(@as(f64, @floatFromInt(v_u)) / @as(f64, @floatFromInt(@max(k, 1))));
            const chunk: usize = @min(v_u, @as(usize, @intFromFloat(@max(16.0, @min(256.0, bal)))));
            const groups = (v_u + chunk - 1) / chunk;
            var cand_vals: A = undefined;
            var cand_ids: A = undefined;
            if (k >= groups or k * chunk >= v_u) {
                const ord = try g.argsort(try g.neg(scores), 0);
                cand_ids = try g.sliceAxis(ord, 0, 0, k_i);
                cand_vals = try g.take(scores, cand_ids, 0);
            } else {
                const pad_n: c_int = @intCast(groups * chunk - v_u);
                const padded = if (pad_n > 0)
                    try g.concat(&.{ scores, try g.full(&.{pad_n}, self.neg_inf_1, .float32) }, 0)
                else
                    scores;
                const grid = try g.reshape(padded, &.{ @intCast(groups), @intCast(chunk) });
                const gmax = try g.max(grid, 1, false);
                const g_ord = try g.argsort(try g.neg(gmax), 0);
                const top_g = try g.sliceAxis(g_ord, 0, 0, k_i); // [k]
                const sub_vals = try g.reshape(try g.take(grid, top_g, 0), &.{@intCast(k * chunk)});
                const base_ids = try g.mul(try g.reshape(try g.astype(top_g, .int32), &.{ k_i, 1 }), try g.adopt(mlx.mlx_array_new_int(@intCast(chunk))));
                const sub_ids = try g.reshape(try g.add(base_ids, try g.arange(0, @floatFromInt(chunk), 1, .int32)), &.{@intCast(k * chunk)});
                const s_ord = try g.argsort(try g.neg(sub_vals), 0);
                const pick_k = try g.sliceAxis(s_ord, 0, 0, k_i);
                cand_vals = try g.take(sub_vals, pick_k, 0);
                cand_ids = try g.take(sub_ids, pick_k, 0);
            }

            const probs = try g.softmax(cand_vals, 0, true);
            var kept = probs;
            if (s.top_p < 1.0) {
                const cum = try g.call(mlx.mlx_cumsum_axis, .{ probs, @as(c_int, 0), false, false, mlx.mlx_optional_dtype{ .value = .float32, .has_value = false } });
                const ranks = try g.arange(0, @floatFromInt(k), 1, .int32);
                const past_floor = try g.call(mlx.mlx_greater_equal, .{ ranks, try g.adopt(mlx.mlx_array_new_int(@intCast(top_p_floor))) });
                const removed = try g.call(mlx.mlx_logical_and, .{ past_floor, try g.greater(cum, try g.scalar(s.top_p, .float32)) });
                kept = try g.where(removed, try g.scalar(0, .float32), probs);
            }
            const cdf = try g.call(mlx.mlx_cumsum_axis, .{ kept, @as(c_int, 0), false, true, mlx.mlx_optional_dtype{ .value = .float32, .has_value = false } });
            const thresh = try g.mul(try g.sum(kept, 0, false), try g.scalar(u_draw, .float32));
            const idx = try g.argmax(try g.greater(cdf, thresh), 0, false);
            break :blk try g.reshape(try g.astype(try g.take(cand_ids, idx, 0), .int32), &.{1});
        };

        const slot: c_int = @intCast(step % s.penalty_window);
        const next_hist = try g.sliceUpdate(hist_gpu, local_tok, &.{slot}, &.{slot + 1});
        const global_tok = if (ph.base_id == 0) local_tok else try g.add(local_tok, try g.adopt(mlx.mlx_array_new_int(ph.base_id)));
        return .{ .global_tok = try parent.keep(global_tok), .next_hist = try parent.keep(next_hist) };
    }

    const Generated = struct {
        ids: []u32,
        truncated: bool,
        /// True when pipelined GPU decode already forwarded `phase.end()` into `cond_kv`.
        end_in_kv: bool = false,
    };

    /// Sample one phase to its end marker or `s.max_tokens`.
    /// On GPU: slices `lm_head` to the phase's vocab, batches CFG as `B=2`, samples lazily on GPU,
    /// and pipelines step `N+1` via `mlx_async_eval` before reading step `N`'s 4-byte token id.
    /// If `cond_kv` is supplied, extends it in place (reusing earlier phases' KV cache).
    fn generateTokens(
        self: *Engine,
        a: std.mem.Allocator,
        prefix: []const u32,
        negative: ?[]const u32,
        cfg_scale: f32,
        s: Sampling,
        phase: Phase,
        seed: u64,
        top_p_floor: usize,
        progress: ?sse.Progress,
    ) !Generated {
        return self.generateTokensWithKv(a, prefix, negative, null, cfg_scale, s, phase, seed, top_p_floor, progress);
    }

    fn generateTokensWithKv(
        self: *Engine,
        a: std.mem.Allocator,
        prefix_new: []const u32,
        negative: ?[]const u32,
        ext_cond_kv: ?*Kv,
        cfg_scale: f32,
        s: Sampling,
        phase: Phase,
        seed: u64,
        top_p_floor: usize,
        progress: ?sse.Progress,
    ) !Generated {
        if (self.use_gpu_fast) {
            return self.generateTokensGpu(a, prefix_new, negative, ext_cond_kv, cfg_scale, s, phase, seed, top_p_floor, progress);
        }
        // CPU path (Fixture bit-exact parity with Scope oracle).
        const stage = @tagName(phase);
        var g = Graph.init(a, self.s);
        defer g.deinit();
        var own_cond: ?Kv = null;
        defer if (own_cond) |*k| k.deinit();
        var uncond_kv: ?Kv = null;
        defer if (uncond_kv) |*k| k.deinit();
        const cond_kv: *Kv = if (ext_cond_kv) |ek| ek else blk: {
            own_cond = try Kv.init(&g, self.cfg, prefix_new.len + s.max_tokens);
            break :blk &own_cond.?;
        };
        const n_kv: usize = if (negative != null) 2 else 1;
        if (negative) |neg| uncond_kv = try Kv.init(&g, self.cfg, neg.len + s.max_tokens);

        var sampler = Sampler.init(a, seed);
        defer sampler.deinit();
        var history: std.ArrayList(u32) = .empty;
        errdefer history.deinit(a);
        const host = try a.alloc(f32, VOCAB);
        defer a.free(host);

        var feed: [2][]const u32 = .{ prefix_new, negative orelse &.{} };
        var eos = false;
        var step: u32 = 0;
        while (step < s.max_tokens) : (step += 1) {
            if (progress) |p| {
                if (p.boundary()) return error.Cancelled;
                if (step % FRAME_RATE == 0) p.emit(stage, step, 0);
            }
            var sg = g.scope();
            defer sg.deinit();
            const cond = try self.arForward(&sg, feed[0], cond_kv);
            var logits = cond;
            if (n_kv == 2) {
                const uncond = try self.arForward(&sg, feed[1], &uncond_kv.?);
                logits = try sg.add(uncond, try sg.mulScalar(try sg.sub(cond, uncond), cfg_scale));
            }
            const f = try sg.astype(logits, .float32);
            try ops.eval(f);
            @memcpy(host, (mlx.mlx_array_data_float32(f) orelse return error.NoData)[0..VOCAB]);
            const token = try sampler.pick(host, s, history.items, step, phase, top_p_floor);
            if (token == phase.end()) {
                eos = true;
                break;
            }
            try history.append(a, token);
            feed = .{ history.items[history.items.len - 1 ..], history.items[history.items.len - 1 ..] };
        }
        if (progress) |p| p.emit(stage, step, 0);
        return .{ .ids = try history.toOwnedSlice(a), .truncated = !eos };
    }

    fn asyncEvalOne(arr: A) !void {
        const v = mlx.mlx_vector_array_new_data(&[_]A{arr}, 1);
        defer _ = mlx.mlx_vector_array_free(v);
        try mlx.check(mlx.mlx_async_eval(v));
    }

    fn readToken(arr: A) !u32 {
        try ops.eval(arr);
        var val: i32 = 0;
        try mlx.check(mlx.mlx_array_item_int32(&val, arr));
        return @intCast(val);
    }

    fn generateTokensGpu(
        self: *Engine,
        a: std.mem.Allocator,
        prefix_new: []const u32,
        negative: ?[]const u32,
        ext_cond_kv: ?*Kv,
        cfg_scale: f32,
        s: Sampling,
        phase: Phase,
        seed: u64,
        top_p_floor: usize,
        progress: ?sse.Progress,
    ) !Generated {
        const stage = @tagName(phase);
        const ph = self.phaseHead(phase);
        var g = Graph.init(a, self.s);
        defer g.deinit();

        var own_cond: ?Kv = null;
        defer if (own_cond) |*k| k.deinit();
        var uncond_kv: ?Kv = null;
        defer if (uncond_kv) |*k| k.deinit();
        const cond_kv: *Kv = if (ext_cond_kv) |ek| ek else blk: {
            own_cond = try Kv.initOn(a, self.s, self.cfg, kvRoundUp(prefix_new.len + @min(s.max_tokens, 1024)));
            break :blk &own_cond.?;
        };
        const has_cfg = negative != null;
        if (negative) |neg| {
            uncond_kv = try Kv.initOn(a, self.s, self.cfg, kvRoundUp(neg.len + @min(s.max_tokens, 1024)));
        }

        // Fixed-width GPU history ring buffer initialized to sentinel `v_len` (points to -inf).
        const w_len: c_int = @intCast(s.penalty_window);
        var hist_gpu = try g.full(&.{w_len}, try g.adopt(mlx.mlx_array_new_int(ph.v_len)), .int32);

        var prng = std.Random.DefaultPrng.init(seed);
        var history: std.ArrayList(u32) = .empty;
        errdefer history.deinit(a);

        // Step 0: prefill the uncached suffix (and negative prefix for CFG), then lazy GPU sample.
        var pending_tok: A = undefined;
        {
            var sg = g.scope();
            defer sg.deinit();
            const x_cond = try self.embedIds(&sg, prefix_new);
            const cond = try self.arTrunk(&sg, x_cond, cond_kv, ph.head);
            var logits = cond;
            if (has_cfg) {
                const x_uncond = try self.embedIds(&sg, negative.?);
                const uncond = try self.arTrunk(&sg, x_uncond, &uncond_kv.?, ph.head);
                logits = try sg.add(uncond, try sg.mulScalar(try sg.sub(cond, uncond), cfg_scale));
            }
            const drawn = try self.gpuSample(&g, logits, ph, phase, s, hist_gpu, 0, &prng, top_p_floor);
            g.drop(hist_gpu);
            hist_gpu = drawn.next_hist;
            pending_tok = drawn.global_tok;
            try asyncEvalOne(pending_tok);
        }

        var eos = false;
        var end_in_kv = false;
        var resolved: u32 = 0;
        var next_step: u32 = 1;
        while (resolved < s.max_tokens) {
            if (progress) |p| {
                if (p.boundary()) return error.Cancelled;
                if (resolved % FRAME_RATE == 0) p.emit(stage, resolved, 0);
            }

            // Pipeline lookahead step `next_step` on GPU BEFORE reading back `pending_tok`!
            var lookahead_tok: ?A = null;
            if (next_step < s.max_tokens) {
                var sg = g.scope();
                defer sg.deinit();
                const logits = if (has_cfg)
                    try self.arForwardBatchedCfg(&sg, pending_tok, .{ cond_kv, &uncond_kv.? }, cfg_scale, ph.head)
                else blk: {
                    const x_tok = try sg.reshape(try sg.take(self.embed, pending_tok, 0), &.{ 1, 1, self.cfg.hidden });
                    break :blk try self.arTrunk(&sg, x_tok, cond_kv, ph.head);
                };
                const drawn = try self.gpuSample(&g, logits, ph, phase, s, hist_gpu, next_step, &prng, top_p_floor);
                g.drop(hist_gpu);
                hist_gpu = drawn.next_hist;
                lookahead_tok = drawn.global_tok;
                try asyncEvalOne(lookahead_tok.?);
            }

            // Now read back the 4-byte token id while the GPU is already executing `next_step`.
            const tok = try readToken(pending_tok);
            g.drop(pending_tok);
            if (tok == phase.end()) {
                eos = true;
                end_in_kv = lookahead_tok != null;
                if (lookahead_tok) |lt| g.drop(lt);
                break;
            }
            try history.append(a, tok);
            resolved += 1;
            if (lookahead_tok) |lt| {
                pending_tok = lt;
                next_step += 1;
            } else break;
        }
        if (progress) |p| p.emit(stage, resolved, 0);
        return .{ .ids = try history.toOwnedSlice(a), .truncated = !eos, .end_in_kv = end_in_kv };
    }

    // ── NAR path ─────────────────────────────────────────────────────────

    /// The AR path over `ids` once (causal), keeping each layer's K/V in `parent` for the NAR queries.
    fn arPrefillKv(self: *Engine, parent: *Graph, ids: []const u32, out: []ArKv) !usize {
        var g0 = parent.scope();
        defer g0.deinit();
        var x = try self.embedIds(&g0, ids);
        var normed: ?A = null;
        var made: usize = 0;
        for (self.layers, out, 0..) |*l, *slot, li| {
            var g = g0.scope();
            defer g.deinit();
            const h = normed orelse try g.rmsNorm(x, l.ar.ln, self.cfg.eps);
            const r = try self.qkvNormed(&g, &l.ar, h, null, 0);
            const attn = try g.sdpa(r.q, r.k, r.v, self.scale(), .causal);
            const next_ln: ?A = if (li + 1 < self.layers.len) self.layers[li + 1].ar.ln else null;
            const res = try self.finishFlat(&g0, &l.ar, x, try g.mergeHeads(attn), next_ln);
            slot.* = .{ .k = try parent.keep(r.k), .v = try parent.keep(r.v) };
            made += 1;
            g0.drop(x);
            if (normed) |n| g0.drop(n);
            x = res.x;
            normed = res.normed;
            if (!self.use_gpu_fast) {
                const triple = [_]A{ x, slot.k, slot.v };
                const ev = mlx.mlx_vector_array_new_data(&triple, triple.len);
                defer _ = mlx.mlx_vector_array_free(ev);
                try mlx.check(mlx.mlx_eval(ev));
            }
        }
        if (self.use_gpu_fast and made > 0) {
            const ev = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(ev);
            for (out[0..made]) |slot| {
                _ = mlx.mlx_vector_array_append_value(ev, slot.k);
                _ = mlx.mlx_vector_array_append_value(ev, slot.v);
            }
            try mlx.check(mlx.mlx_eval(ev));
        }
        return made;
    }

    /// Flow-matching velocity [T,64] for `state` [T,64] at logit-time `raw_t`, as one bidirectional
    /// canvas of LATENT_START + frames + LATENT_END rows after the AR prefix.
    fn velocity(self: *Engine, parent: *Graph, state: A, raw_t: f32, ar_kv: []const ArKv, ar_len: c_int) !A {
        return self.velocityOpt(parent, state, raw_t, ar_kv, null, null, ar_len, null, null);
    }

    fn velocityOpt(
        self: *Engine,
        parent: *Graph,
        state: A,
        raw_t: f32,
        ar_kv: ?[]const ArKv,
        nar_kv_buf: ?[]ArKv,
        nar_kv_g: ?*Graph,
        ar_len: c_int,
        pos_slice_opt: ?A,
        nar_offsets_opt: ?A,
    ) !A {
        var g0 = parent.scope();
        defer g0.deinit();
        const frames = ops.shape(state)[0];
        const n = frames + 2;
        const dt = ops.dtype(state);
        // t is rounded through the state's dtype, as the reference's weak-typed scalar is.
        const t = try g0.sigmoid(try g0.astype(try g0.scalar(raw_t, .float32), dt));
        const x0 = try project(&g0, &self.vae2llm, try g0.reshape(try g0.padAxis(state, 0, 1, 1), &.{ 1, n, LATENT_DIM }));
        const temb = try self.timeEmbedding(&g0, t, dt);
        const pos = pos_slice_opt orelse try g0.sliceAxis(self.pos_embed, 0, 0, n);
        var x = try g0.add(try g0.add(x0, temb), pos);
        const offsets = nar_offsets_opt orelse if (self.use_gpu_fast) try g0.fromSlice(i32, &.{ar_len}, &.{1}) else null;
        var normed: ?A = null;
        for (self.layers, 0..) |*l, li| {
            var g = g0.scope();
            defer g.deinit();
            const h = normed orelse try g.rmsNorm(x, l.nar.ln, self.cfg.eps);
            const r = try self.qkvNormed(&g, &l.nar, h, offsets, ar_len);
            const kv_full: ArKv = if (nar_kv_buf) |bufs| blk: {
                // In-place tail update on pre-allocated [1, KV, ar_len + n, 128] canvas (avoids copying ar_kv).
                const kg = nar_kv_g.?;
                const start_idx = [_]c_int{ 0, 0, ar_len, 0 };
                const stop_idx = [_]c_int{ 1, self.cfg.kv_heads, ar_len + n, self.cfg.hd };
                const nk = try kg.sliceUpdate(bufs[li].k, r.k, &start_idx, &stop_idx);
                kg.drop(bufs[li].k);
                bufs[li].k = nk;
                const nv = try kg.sliceUpdate(bufs[li].v, r.v, &start_idx, &stop_idx);
                kg.drop(bufs[li].v);
                bufs[li].v = nv;
                break :blk .{ .k = nk, .v = nv };
            } else blk: {
                const kv = ar_kv.?[li];
                break :blk .{
                    .k = try g.concat(&.{ kv.k, r.k }, 2),
                    .v = try g.concat(&.{ kv.v, r.v }, 2),
                };
            };
            const attn = try g.sdpa(r.q, kv_full.k, kv_full.v, self.scale(), .none);
            const attn_flat = try g.mergeHeads(attn);
            const next_ln: A = if (li + 1 < self.layers.len) self.layers[li + 1].nar.ln else self.norm;
            const res = try self.finishFlat(&g0, &l.nar, x, attn_flat, next_ln);
            g0.drop(x);
            if (normed) |nm| g0.drop(nm);
            x = res.x;
            normed = res.normed;
            if (!self.use_gpu_fast) try ops.eval(x);
        }
        const final_n = normed orelse try g0.rmsNorm(x, self.norm, self.cfg.eps);
        const v = try project(&g0, &self.llm2vae, final_n);
        return parent.keep(try g0.reshape(try g0.sliceAxis(v, 1, 1, n - 1), &.{ frames, LATENT_DIM }));
    }

    /// Sinusoidal embedding of the scalar `t` → MLP → [1,1,hidden].
    fn timeEmbedding(self: *Engine, parent: *Graph, t: A, dt: mlx.mlx_dtype) !A {
        var g = parent.scope();
        defer g.deinit();
        const freqs_arr = if (self.time_freqs.ctx != null) self.time_freqs else blk: {
            var freqs: [TIME_FREQ / 2]f32 = undefined;
            for (&freqs, 0..) |*f, i| f.* = @exp(-@log(@as(f32, 10000)) * @as(f32, @floatFromInt(i)) / (TIME_FREQ / 2));
            break :blk try g.fromSlice(f32, &freqs, &.{ 1, TIME_FREQ / 2 });
        };
        const args = try g.mul(try g.reshape(try g.astype(t, .float32), &.{ 1, 1 }), freqs_arr);
        const emb = try g.astype(try g.concat(&.{ try g.cos(args), try g.sin(args) }, -1), dt);
        const h = try project(&g, &self.time_fc2, try g.silu(try project(&g, &self.time_fc1, emb)));
        return parent.keep(try g.reshape(h, &.{ 1, 1, self.cfg.hidden }));
    }

    /// Latents [frames,64] f32: midpoint ODE from noise at t=1 to 0, one context chunk at a time.
    fn synthesize(self: *Engine, parent: *Graph, prefix: []const u32, codec: []const u32, seed: u64, steps: u32, progress: ?sse.Progress) !A {
        return self.synthesizeWithKv(parent, prefix, codec, null, false, seed, steps, progress);
    }

    /// `synthesize` that optionally reuses `ar_kv_in` (the semantic AR KV cache) for chunk 0,
    /// eliminating the redundant 6k–10k-token `arPrefillKv` causal prefill!
    fn synthesizeWithKv(
        self: *Engine,
        parent: *Graph,
        prefix: []const u32,
        codec: []const u32,
        ar_kv_in: ?*Kv,
        music_end_in_kv: bool,
        seed: u64,
        steps: u32,
        progress: ?sse.Progress,
    ) !A {
        defer if (self.has_w8a8) w8a8.dropMemo();
        var g = parent.scope();
        defer g.deinit();
        const a = g.a;
        const key = try g.call(mlx.mlx_random_key, .{seed});
        const frames: c_int = @intCast(codec.len);
        const noise = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ frames, LATENT_DIM }, 2, .float32, 0, 1, key });

        const size = chunkSize(prefix.len);
        if (codec.len == 0 or size == 0) return error.NoAcousticContext;
        const n_chunks = (codec.len + size - 1) / size;
        var pieces = try a.alloc(A, n_chunks);
        defer a.free(pieces);
        var made: usize = 0;

        const dt = 1.0 / @as(f32, @floatFromInt(steps));
        var start: usize = 0;
        while (start < codec.len) : (start += size) {
            const stop = @min(start + size, codec.len);
            const chunk_frames: c_int = @intCast(stop - start);
            const ar_len: c_int = @intCast(prefix.len + (stop - start) + 1);

            // The chunk's K/V and solver state go when the chunk is done.
            var cg = g.scope();
            defer cg.deinit();
            const ar_kv = try a.alloc(ArKv, self.cfg.layers);
            defer a.free(ar_kv);
            var built: usize = 0;

            // Reuse semantic AR KV cache directly for single-chunk songs (zero causal re-prefill!).
            const can_reuse = start == 0 and stop == codec.len and ar_kv_in != null;
            if (can_reuse) {
                const kv = ar_kv_in.?;
                if (!music_end_in_kv) try self.arAppendNoHead(&cg, &.{MUSIC_END}, kv);
                // Materialize the live KV buffers once before slicing/pre-quantizing.
                const ev = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(ev);
                for (0..self.cfg.layers) |li| {
                    ar_kv[li] = .{
                        .k = try cg.sliceAxis(kv.ks[li], 2, 0, ar_len),
                        .v = try cg.sliceAxis(kv.vs[li], 2, 0, ar_len),
                    };
                    _ = mlx.mlx_vector_array_append_value(ev, ar_kv[li].k);
                    _ = mlx.mlx_vector_array_append_value(ev, ar_kv[li].v);
                }
                try mlx.check(mlx.mlx_eval(ev));
                built = self.cfg.layers;
            } else {
                const ar_ids = try a.alloc(u32, @intCast(ar_len));
                defer a.free(ar_ids);
                @memcpy(ar_ids[0..prefix.len], prefix);
                for (codec[start..stop], ar_ids[prefix.len..][0 .. stop - start]) |c, *o| o.* = c + CODEC_OFFSET;
                ar_ids[ar_ids.len - 1] = MUSIC_END;
                built = try self.arPrefillKv(&cg, ar_ids, ar_kv);
            }

            if (!self.use_gpu_fast) _ = mlx.mlx_clear_cache();

            const n = chunk_frames + 2;
            const pos_slice = try cg.sliceAxis(self.pos_embed, 0, 0, n);
            const nar_offsets: ?A = if (self.use_gpu_fast) try cg.fromSlice(i32, &.{ar_len}, &.{1}) else null;
            // Pre-allocate [1, KV, ar_len + n, 128] buffers once per chunk so NFEs update only the tail in-place.
            var nar_kv_g: ?Graph = if (self.use_gpu_fast) cg.scope() else null;
            defer if (nar_kv_g) |*kg| kg.deinit();
            var nar_kv_buf: ?[]ArKv = null;
            defer if (nar_kv_buf) |b| a.free(b);
            if (nar_kv_g) |*kg| {
                const bufs = try a.alloc(ArKv, built);
                const tail_z = try kg.zeros(&.{ 1, self.cfg.kv_heads, n, self.cfg.hd }, .bfloat16);
                const ev = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(ev);
                for (0..built) |li| {
                    bufs[li] = .{
                        .k = try kg.concat(&.{ ar_kv[li].k, tail_z }, 2),
                        .v = try kg.concat(&.{ ar_kv[li].v, tail_z }, 2),
                    };
                    _ = mlx.mlx_vector_array_append_value(ev, bufs[li].k);
                    _ = mlx.mlx_vector_array_append_value(ev, bufs[li].v);
                }
                kg.drop(tail_z);
                try mlx.check(mlx.mlx_eval(ev));
                nar_kv_buf = bufs;
            }
            var state = try cg.astype(try cg.sliceAxis(noise, 0, @intCast(start), @intCast(stop)), .bfloat16);
            for (0..steps) |si| {
                if (progress) |p| {
                    if (p.boundary()) return error.Cancelled;
                    p.emit("nar", @intCast((start / size) * steps + si), @intCast(n_chunks * steps));
                }
                var st = cg.scope();
                defer st.deinit();
                const t = flowTime(@intCast(si), steps);
                const kg_ptr: ?*Graph = if (nar_kv_g != null) &nar_kv_g.? else null;
                const v1 = try self.velocityOpt(&st, state, logitTime(t), if (nar_kv_buf == null) ar_kv[0..built] else null, nar_kv_buf, kg_ptr, ar_len, pos_slice, nar_offsets);
                const mid = try st.sub(state, try st.mulScalar(v1, dt / 2));
                const v2 = try self.velocityOpt(&st, mid, logitTime(t - dt / 2), if (nar_kv_buf == null) ar_kv[0..built] else null, nar_kv_buf, kg_ptr, ar_len, pos_slice, nar_offsets);
                const next = try cg.keep(try st.sub(state, try st.mulScalar(v2, dt)));
                if (self.use_gpu_fast) {
                    if (si == 0) try asyncEvalOne(next) else try scope_mod.queue(next, state);
                } else {
                    try ops.eval(next);
                }
                cg.drop(state);
                state = next;
            }
            if (self.use_gpu_fast) try ops.eval(state);
            pieces[made] = try g.astype(state, .float32);
            made += 1;
        }
        return parent.keep(try g.concat(pieces[0..made], 0));
    }

    // ── VAE ──────────────────────────────────────────────────────────────

    fn vaeW(self: *const Engine, comptime fmt: []const u8, args: anytype) !A {
        return getW(&self.vw, fmt, args);
    }

    fn vaeSnakeParam(self: *const Engine, comptime fmt: []const u8, args: anytype) !A {
        var buf: [160]u8 = undefined;
        const key = try std.fmt.bufPrint(&buf, fmt, args);
        if (self.vae_snake_f32.get(key)) |a| return a;
        return self.vw.get(key) orelse error.MissingWeight;
    }

    fn vaeBias(self: *const Engine, comptime fmt: []const u8, args: anytype) !?A {
        var buf: [160]u8 = undefined;
        return self.vw.get(try std.fmt.bufPrint(&buf, fmt ++ ".bias", args));
    }

    /// Snake with log-stored alpha/beta; uses fused single-pass Metal kernel on GPU.
    fn snake(self: *const Engine, parent: *Graph, x: A, comptime fmt: []const u8, args: anytype) !A {
        return self.snakeBias(parent, x, null, fmt, args);
    }

    fn snakeBias(self: *const Engine, parent: *Graph, x: A, bias: ?A, comptime fmt: []const u8, args: anytype) !A {
        if (self.use_gpu_fast) {
            const la = try self.vaeSnakeParam(fmt ++ ".alpha", args);
            const lb = try self.vaeSnakeParam(fmt ++ ".beta", args);
            if (try oobleck.snakeBetaLog(x, la, lb, bias, parent.s)) |y| return parent.adopt(y);
        }
        var g = parent.scope();
        defer g.deinit();
        const xb = if (bias) |b| try g.add(x, b) else x;
        return parent.keep(try snake_block.snakeBetaLog(&g, xb, try self.vaeW(fmt ++ ".alpha", args), try self.vaeW(fmt ++ ".beta", args)));
    }

    fn convRaw(self: *const Engine, parent: *Graph, x: A, comptime fmt: []const u8, args: anytype, padding: c_int, dilation: c_int) !A {
        return parent.conv1d(x, try self.vaeW(fmt ++ ".weight", args), 1, padding, dilation, 1);
    }

    fn convPw(self: *const Engine, parent: *Graph, x: A, comptime fmt: []const u8, args: anytype) !A {
        var buf: [160]u8 = undefined;
        const key = try std.fmt.bufPrint(&buf, fmt ++ ".weight", args);
        if (self.vae_pw.get(key)) |wt| {
            var g = parent.scope();
            defer g.deinit();
            const sh = ops.shape(x);
            const y2 = try g.matmul(try g.reshape(x, &.{ sh[1], sh[2] }), wt);
            return parent.keep(try g.reshape(y2, &.{ sh[0], sh[1], ops.shape(wt)[1] }));
        }
        return self.convRaw(parent, x, fmt, args, 0, 1);
    }

    fn evalPair(a0: A, a1: A) !void {
        const pair = [_]A{ a0, a1 };
        const ev = mlx.mlx_vector_array_new_data(&pair, 2);
        defer _ = mlx.mlx_vector_array_free(ev);
        try mlx.check(mlx.mlx_eval(ev));
    }

    fn conv(self: *const Engine, parent: *Graph, x: A, comptime fmt: []const u8, args: anytype, padding: c_int, dilation: c_int) !A {
        var g = parent.scope();
        defer g.deinit();
        const y = try self.convRaw(&g, x, fmt, args, padding, dilation);
        const bias = try self.vaeBias(fmt, args);
        return parent.keep(if (bias) |b| try g.add(y, b) else y);
    }

    fn convTFast(self: *const Engine, parent: *Graph, x: A, bi: usize, li: usize, stride: c_int) !A {
        if (self.use_gpu_fast and bi < self.vae_conv_t1.len) {
            if (self.vae_conv_t1[bi]) |ct| {
                var g = parent.scope();
                defer g.deinit();
                const sh = ops.shape(x);
                const poly = try g.matmul(try g.reshape(x, &.{ sh[1], sh[2] }), ct.w_poly);
                if (try oobleck.convT1Overlap(poly, ct.bias, ct.stride, ct.c_out, g.s)) |y| {
                    return parent.adopt(y);
                }
            }
        }
        var g = parent.scope();
        defer g.deinit();
        const up = try g.convTranspose1d(x, try self.vaeW("layers.{d}.layers.1.weight", .{li}), stride, @divTrunc(stride + 1, 2), 1, 0, 1);
        return parent.keep(try g.add(up, try self.vaeW("layers.{d}.layers.1.bias", .{li})));
    }

    fn resUnit(self: *const Engine, parent: *Graph, x: A, block: usize, unit: usize, dilation: c_int) !A {
        var g = parent.scope();
        defer g.deinit();
        const a1 = try self.snake(&g, x, "layers.{d}.layers.{d}.layers.0", .{ block, unit });
        const c1 = try self.conv(&g, a1, "layers.{d}.layers.{d}.layers.1", .{ block, unit }, 3 * dilation, dilation);
        const a2 = try self.snake(&g, c1, "layers.{d}.layers.{d}.layers.2", .{ block, unit });
        return parent.keep(try g.add(x, try self.conv(&g, a2, "layers.{d}.layers.{d}.layers.3", .{ block, unit }, 0, 1)));
    }

    /// Evaluates `next`, frees `prev` (both `g`'s) and hands the freed buffers back (CPU/unfused path).
    fn advance(g: *Graph, prev: A, next: A) !A {
        try ops.eval(next);
        g.drop(prev);
        _ = mlx.mlx_clear_cache();
        return next;
    }

    /// Latents [1,L,64] f32 → audio [1,decodedLen(L),2] f32.
    /// On GPU: chains `conv1.bias + snake2` and `conv2.bias + residual + next snake1` in single-pass
    /// Metal kernels, uses polyphase GEMM + overlap-add for all `conv_transpose1d` stages (even + odd
    /// strides), and evaluates once per stage with zero `mlx_clear_cache()` churn inside the tile.
    fn decodeWindow(self: *const Engine, parent: *Graph, z: A) !A {
        const d = self.vae_parsed.value.decoder_config;
        const n = d.strides.len;
        if (!self.use_gpu_fast) {
            var g0 = parent.scope();
            defer g0.deinit();
            var h = try self.conv(&g0, z, "layers.0", .{}, 3, 1);
            for (0..n) |bi| {
                const stride = d.strides[n - 1 - bi];
                const li = bi + 1;
                {
                    var g = g0.scope();
                    defer g.deinit();
                    const y = try self.snake(&g, h, "layers.{d}.layers.0", .{li});
                    const up = try g.convTranspose1d(y, try self.vaeW("layers.{d}.layers.1.weight", .{li}), stride, @divTrunc(stride + 1, 2), 1, 0, 1);
                    h = try advance(&g0, h, try g0.keep(try g.add(up, try self.vaeW("layers.{d}.layers.1.bias", .{li}))));
                }
                inline for (.{ .{ 2, 1 }, .{ 3, 3 }, .{ 4, 9 } }) |u| {
                    var g = g0.scope();
                    defer g.deinit();
                    h = try advance(&g0, h, try g0.keep(try self.resUnit(&g, h, li, u[0], u[1])));
                }
            }
            const a1 = try self.snake(&g0, h, "layers.{d}", .{n + 1});
            return parent.keep(try self.conv(&g0, a1, "layers.{d}", .{n + 2}, 3, 1));
        }

        var g0 = parent.scope();
        defer g0.deinit();
        const z_in = if (self.vae_f16 and ops.dtype(z) != .float16) try g0.astype(z, .float16) else z;
        var sn_next: A = blk: {
            var g = g0.scope();
            defer g.deinit();
            const c0 = try self.convRaw(&g, z_in, "layers.0", .{}, 3, 1);
            const b0 = try self.vaeBias("layers.0", .{});
            break :blk try g0.keep(try self.snakeBias(&g, c0, b0, "layers.1.layers.0", .{}));
        };
        for (0..n) |bi| {
            const stride = d.strides[n - 1 - bi];
            const li = bi + 1;
            var cur = try self.convTFast(&g0, sn_next, bi, li, stride);
            const wide_stage = ops.shape(cur)[1] >= 400_000;
            g0.drop(sn_next);
            sn_next = try self.snake(&g0, cur, "layers.{d}.layers.2.layers.0", .{li});
            if (wide_stage) try evalPair(cur, sn_next);

            const units = .{ .{ 2, 1 }, .{ 3, 3 }, .{ 4, 9 } };
            inline for (units, 0..) |u, ui| {
                var g = g0.scope();
                defer g.deinit();
                const c1 = try self.convRaw(&g, sn_next, "layers.{d}.layers.{d}.layers.1", .{ li, u[0] }, 3 * u[1], u[1]);
                const b1 = try self.vaeBias("layers.{d}.layers.{d}.layers.1", .{ li, u[0] });
                const s2 = try self.snakeBias(&g, c1, b1, "layers.{d}.layers.{d}.layers.2", .{ li, u[0] });
                const c2 = try self.convPw(&g, s2, "layers.{d}.layers.{d}.layers.3", .{ li, u[0] });
                const b2 = try self.vaeBias("layers.{d}.layers.{d}.layers.3", .{ li, u[0] });

                const next_a: A = if (ui + 1 < units.len)
                    try self.vaeSnakeParam("layers.{d}.layers.{d}.layers.0.alpha", .{ li, units[ui + 1][0] })
                else if (bi + 1 < n)
                    try self.vaeSnakeParam("layers.{d}.layers.0.alpha", .{li + 1})
                else
                    try self.vaeSnakeParam("layers.{d}.alpha", .{n + 1});
                const next_b: A = if (ui + 1 < units.len)
                    try self.vaeSnakeParam("layers.{d}.layers.{d}.layers.0.beta", .{ li, units[ui + 1][0] })
                else if (bi + 1 < n)
                    try self.vaeSnakeParam("layers.{d}.layers.0.beta", .{li + 1})
                else
                    try self.vaeSnakeParam("layers.{d}.beta", .{n + 1});

                if (try oobleck.snakeResBetaLog(cur, c2, b2, next_a, next_b, g.s)) |ro| {
                    g0.drop(cur);
                    g0.drop(sn_next);
                    cur = try g0.adopt(ro.sum);
                    sn_next = try g0.adopt(ro.y);
                } else {
                    const c2b = if (b2) |bb| try g.add(c2, bb) else c2;
                    const nxt = try g0.keep(try g.add(cur, c2b));
                    g0.drop(cur);
                    g0.drop(sn_next);
                    cur = nxt;
                    sn_next = try g0.keep(try snake_block.snakeBetaLog(&g, cur, next_a, next_b));
                }
                if (wide_stage and ui + 1 < units.len) try evalPair(cur, sn_next);
            }
            g0.drop(cur);
            try ops.eval(sn_next);
        }
        const raw_out = try self.conv(&g0, sn_next, "layers.{d}", .{n + 2}, 3, 1);
        return parent.keep(if (ops.dtype(raw_out) != .float32) try g0.astype(raw_out, .float32) else raw_out);
    }

    fn decodeCore(self: *const Engine) usize {
        const cap: usize = if (self.vae_f16) DECODE_CORE_FRAMES_F16 else DECODE_CORE_FRAMES;
        return @min(self.vae_parsed.value.decode_core_frames, cap);
    }

    /// Latents [frames,64] → interleaved stereo f32 (owned): cores decoded with a halo of context
    /// on each side, then cropped exactly, so tiles join without a crossfade.
    fn decodeLatents(self: *const Engine, a: std.mem.Allocator, latents: A, core: usize, progress: ?sse.Progress) ![]f32 {
        defer _ = mlx.mlx_clear_cache();
        const d = self.vae_parsed.value.decoder_config;
        const vf = self.vae_parsed.value;
        const frames: usize = @intCast(ops.shape(latents)[0]);
        const hop = hopOf(d.strides);
        const total = decodedLen(d.strides, frames);
        const out = try a.alloc(f32, total * 2);
        errdefer a.free(out);
        const n_tiles = (frames + core - 1) / core;
        var tile: usize = 0;
        var start: usize = 0;
        while (start < frames) : (start += core) {
            if (progress) |p| {
                if (p.boundary()) return error.Cancelled;
                p.emit("decode", @intCast(tile), @intCast(n_tiles));
            }
            tile += 1;
            const end = @min(frames, start + core);
            const left = start -| vf.decode_halo_frames;
            const right = @min(frames, end + vf.decode_halo_frames);
            var g = Graph.init(a, self.s);
            defer g.deinit();
            const z = try g.reshape(try g.sliceAxis(latents, 0, @intCast(left), @intCast(right)), &.{ 1, @intCast(right - left), LATENT_DIM });
            const flat = try g.contiguous(try self.decodeWindow(&g, z));
            try ops.eval(flat);
            const data = mlx.mlx_array_data_float32(flat) orelse return error.NoData;
            const crop = (start - left) * hop;
            const take = @min(end * hop, total) - start * hop;
            @memcpy(out[start * hop * 2 ..][0 .. take * 2], data[crop * 2 ..][0 .. take * 2]);
        }
        if (progress) |p| p.emit("decode", @intCast(n_tiles), @intCast(n_tiles));
        return out;
    }

    // ── song ─────────────────────────────────────────────────────────────

    pub fn generate(self: *Engine, allocator: std.mem.Allocator, req: Request, progress: ?sse.Progress) !Song {
        const io = std.Io.Threaded.global_single_threaded.io();
        const t_total0 = std.Io.Timestamp.now(io, .awake).toNanoseconds();
        const steps = req.steps orelse self.gen.ode_steps;
        const text = try promptText(allocator, req.cot, req.style, req.lyrics);
        defer allocator.free(text);
        const text_ids = try self.textIds(allocator, text);
        defer allocator.free(text_ids);
        // The reference's cot=off arithmetic keeps the top 3 through top-p, every other path the top 1.
        const floor: usize = if (req.cot == .off) 3 else 1;

        var abc_ids: []u32 = &.{};
        var abc_text: ?[]u8 = null;
        errdefer if (abc_text) |t| allocator.free(t);
        defer allocator.free(abc_ids);

        // One continuous AR KV cache carried across abc → semantic → nar (eliminates 2 full prefills!).
        var cond_kv: ?Kv = null;
        defer if (cond_kv) |*kv| kv.deinit();
        var abc_end_in_kv = false;
        var abc_ns: i96 = 0;

        if (req.cot != .off) {
            if (req.abc) |score| {
                abc_ids = try self.tok.encode(allocator, score);
                abc_text = try allocator.dupe(u8, score);
            } else {
                const open = try assemblePrefix(allocator, text_ids, req.cot, null);
                defer allocator.free(open);
                if (open.len + ABC_MAX_TOKENS > CONTEXT) return error.PromptTooLong;
                log.info("[yue2] planning the ABC score ({s}, prefix {d})\n", .{ @tagName(req.cot), open.len });
                const t_abc0 = std.Io.Timestamp.now(io, .awake).toNanoseconds();
                cond_kv = try Kv.initOn(allocator, self.s, self.cfg, kvRoundUp(open.len + @min(self.gen.abc.max_tokens, 1024)));
                const g = try self.generateTokensWithKv(allocator, open, null, &cond_kv.?, 1.0, self.gen.abc, .abc, req.seed, floor, progress);
                abc_ns = std.Io.Timestamp.now(io, .awake).toNanoseconds() - t_abc0;
                abc_ids = g.ids;
                abc_end_in_kv = g.end_in_kv;
                abc_text = try self.tok.decode(allocator, abc_ids, false);
                if (g.truncated) log.info("[yue2] ABC hit max_tokens\n", .{});
            }
        }

        const prefix = try assemblePrefix(allocator, text_ids, req.cot, abc_ids);
        defer allocator.free(prefix);
        var samp = self.gen.semantic;
        samp.max_tokens = @min(samp.max_tokens, req.max_frames);
        samp.min_tokens = @min(samp.min_tokens, samp.max_tokens);
        if (prefix.len + samp.max_tokens > CONTEXT) return error.PromptTooLong;
        const guidance = req.cfg_scale orelse req.cot.guidance();
        var negative: ?[]u32 = null;
        defer if (negative) |n| allocator.free(n);
        if (guidance != 1) {
            const instruction_ids = try self.textIds(allocator, req.cot.instruction());
            defer allocator.free(instruction_ids);
            negative = try assembleNegative(allocator, instruction_ids, req.cot, abc_ids);
        }

        // If `abc` populated `cond_kv`, feed only the 1–2 closing tokens instead of re-prefilling `prefix`!
        const sem_feed: []const u32 = if (cond_kv != null)
            (if (abc_end_in_kv) &.{MUSIC_START} else &.{ ABC_END, MUSIC_START })
        else blk: {
            cond_kv = try Kv.initOn(allocator, self.s, self.cfg, kvRoundUp(prefix.len + @min(samp.max_tokens, 1024)));
            break :blk prefix;
        };

        log.info("[yue2] semantic: prefix {d} tokens, cfg {d:.2}, up to {d} frames\n", .{ prefix.len, guidance, samp.max_tokens });
        const t_sem0 = std.Io.Timestamp.now(io, .awake).toNanoseconds();
        const sem = try self.generateTokensWithKv(allocator, sem_feed, negative, &cond_kv.?, guidance, samp, .semantic, req.seed, floor, progress);
        const sem_ns = std.Io.Timestamp.now(io, .awake).toNanoseconds() - t_sem0;
        defer allocator.free(sem.ids);
        if (sem.ids.len == 0) return error.NoAudioFrames;
        if (sem.truncated) log.info("[yue2] semantic hit max_tokens\n", .{});
        const codec = try allocator.alloc(u32, sem.ids.len);
        defer allocator.free(codec);
        for (sem.ids, codec) |id, *c| c.* = id - CODEC_OFFSET;

        log.info("[yue2] nar: {d} frames ({d:.1}s), {d} midpoint steps\n", .{ codec.len, @as(f32, @floatFromInt(codec.len)) / FRAME_RATE, steps });
        const t_nar0 = std.Io.Timestamp.now(io, .awake).toNanoseconds();
        var nar = Graph.init(allocator, self.s);
        defer nar.deinit();
        const latents = try self.synthesizeWithKv(&nar, prefix, codec, &cond_kv.?, sem.end_in_kv, req.seed, steps, progress);
        const nar_ns = std.Io.Timestamp.now(io, .awake).toNanoseconds() - t_nar0;
        // Release AR KV cache before VAE decode.
        if (cond_kv) |*kv| {
            kv.deinit();
            cond_kv = null;
        }
        _ = mlx.mlx_clear_cache();

        const t_vae0 = std.Io.Timestamp.now(io, .awake).toNanoseconds();
        const pcm = try self.decodeLatents(allocator, latents, self.decodeCore(), progress);
        defer allocator.free(pcm);
        const wav = try wav_mod.encodePcm16(allocator, pcm, SAMPLE_RATE, 2);
        const vae_ns = std.Io.Timestamp.now(io, .awake).toNanoseconds() - t_vae0;
        const tot_ns = std.Io.Timestamp.now(io, .awake).toNanoseconds() - t_total0;
        const abc_s = @as(f64, @floatFromInt(abc_ns)) / 1e9;
        const sem_s = @as(f64, @floatFromInt(sem_ns)) / 1e9;
        const nar_s = @as(f64, @floatFromInt(nar_ns)) / 1e9;
        const vae_s = @as(f64, @floatFromInt(vae_ns)) / 1e9;
        const tot_s = @as(f64, @floatFromInt(tot_ns)) / 1e9;
        const sem_tps = if (sem_s > 0) @as(f64, @floatFromInt(sem.ids.len)) / sem_s else 0;
        const abc_tps = if (abc_s > 0) @as(f64, @floatFromInt(abc_ids.len)) / abc_s else 0;
        log.info("[yue2] done ({d:.1}s audio in {d:.2}s): abc {d} tok ({d:.2}s, {d:.0} tok/s) | sem {d} tok ({d:.2}s, {d:.0} tok/s) | nar {d:.2}s | vae {d:.2}s\n", .{
            @as(f64, @floatFromInt(codec.len)) / FRAME_RATE,
            tot_s,
            abc_ids.len,
            abc_s,
            abc_tps,
            sem.ids.len,
            sem_s,
            sem_tps,
            nar_s,
            vae_s,
        });
        return .{ .wav = wav, .abc = abc_text };
    }
};

const TIME_FREQ = 256;

fn readFile(io: std.Io, a: std.mem.Allocator, dir: []const u8, name: []const u8) ![]u8 {
    const path = try std.fmt.allocPrint(a, "{s}/{s}", .{ dir, name });
    defer a.free(path);
    const file = try std.Io.Dir.openFileAbsolute(io, path, .{});
    defer file.close(io);
    var rb: [4096]u8 = undefined;
    var rs = file.reader(io, &rb);
    return rs.interface.allocRemaining(a, .limited(16 * 1024 * 1024));
}

// ── tests ──
// Hermetic first, then env-gated oracles (YUE2_TEST_MODEL + YUE2_*, fed by tests/dump_yue2_fixtures.py).

const testing = std.testing;

test "yue2 prefix: the ABC section is open, closed, or skipped per cot" {
    const a = testing.allocator;
    const text = [_]u32{ 11, 12 };
    const abc = [_]u32{ 21, 22, 23 };
    const open = try assemblePrefix(a, &text, .full, null);
    defer a.free(open);
    try testing.expectEqualSlices(u32, &.{ EOD, 11, 12, ABC_START }, open);
    const closed = try assemblePrefix(a, &text, .melody, &abc);
    defer a.free(closed);
    try testing.expectEqualSlices(u32, &.{ EOD, 11, 12, ABC_START, 21, 22, 23, ABC_END, MUSIC_START }, closed);
    // cot=off never plans: an empty section, whatever ids ride along.
    const off = try assemblePrefix(a, &text, .off, &abc);
    defer a.free(off);
    try testing.expectEqualSlices(u32, &.{ EOD, 11, 12, ABC_START, ABC_END, MUSIC_START }, off);
}

test "yue2 negative prefix: the instruction alone, with the same score" {
    const a = testing.allocator;
    const ins = [_]u32{ 5, 6 };
    const abc = [_]u32{ 21, 22 };
    const full = try assembleNegative(a, &ins, .full, &abc);
    defer a.free(full);
    try testing.expectEqualSlices(u32, &.{ EOD, 5, 6, ABC_START, 21, 22, ABC_END, MUSIC_START }, full);
    const off = try assembleNegative(a, &ins, .off, &.{});
    defer a.free(off);
    try testing.expectEqualSlices(u32, &.{ EOD, 5, 6, MUSIC_START }, off);
}

test "yue2 request text names the instruction, tags and lyrics" {
    const a = testing.allocator;
    const t = try promptText(a, .off, "pop", "la");
    defer a.free(t);
    try testing.expectEqualStrings("Generate music with codec tokens from the given conditions.\n[Tags]\npop\n[Lyrics]\nla\n", t);
    try testing.expectEqual(@as(?Cot, .melody), Cot.parse("melody"));
    try testing.expectEqual(@as(?Cot, null), Cot.parse("loud"));
}

test "yue2 decoder length: odd strides lose a sample per stage, 1920 per frame otherwise" {
    const strides = [_]c_int{ 2, 2, 4, 4, 5, 6 };
    try testing.expectEqual(@as(usize, 1920 * 1 - 64), decodedLen(&strides, 1));
    try testing.expectEqual(@as(usize, 1920 * 125 - 64), decodedLen(&strides, 125));
    try testing.expectEqual(@as(usize, 1920), hopOf(&strides));
    try testing.expectEqual(@as(usize, 2 * 7), decodedLen(&.{2}, 7));
}

test "yue2 NAR chunks: half the room left after the prefix, never past the context" {
    try testing.expectEqual(@as(usize, (24576 - 59 - 3) / 2), chunkSize(59));
    try testing.expectEqual(@as(usize, 0), chunkSize(24576));
    try testing.expectEqual(@as(usize, 0), chunkSize(100000));
}

test "yue2 logit time: the model's sigmoid input, clamped" {
    try testing.expectApproxEqAbs(@as(f32, 0), logitTime(0.5), 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 1.0986123), logitTime(0.75), 1e-6);
    try testing.expectEqual(@as(f32, 20), logitTime(1.0));
    try testing.expectEqual(@as(f32, -20), logitTime(0));
    try testing.expectEqual(@as(f32, 1.0), flowTime(0, 32));
    try testing.expectEqual(@as(f32, 0.5), flowTime(16, 32));
}

test "yue2 config: the shipped shape parses, other shapes are named errors" {
    const a = testing.allocator;
    const ok =
        \\{"hidden_size":2048,"num_hidden_layers":28,"num_attention_heads":16,"num_key_value_heads":8,"head_dim":128,
        \\ "intermediate_size":6144,"vocab_size":184704,"rms_norm_eps":1e-6,"rope_theta":1000000,"latent_dim":64,
        \\ "max_latent_frames":24576,"timestep_shift":1.0,"quantization":{"bits":8}}
    ;
    const c = try parseConfig(a, ok);
    try testing.expectEqual(@as(u32, 28), c.layers);
    try testing.expectEqual(@as(u32, 6144), c.ffn);
    const bad_vocab = try std.mem.replaceOwned(u8, a, ok, "184704", "151936");
    defer a.free(bad_vocab);
    try testing.expectError(error.Yue2ConfigUnsupported, parseConfig(a, bad_vocab));
    const shifted = try std.mem.replaceOwned(u8, a, ok, "\"timestep_shift\":1.0", "\"timestep_shift\":3.0");
    defer a.free(shifted);
    try testing.expectError(error.Yue2ConfigUnsupported, parseConfig(a, shifted));
    const ragged = try std.mem.replaceOwned(u8, a, ok, "\"num_key_value_heads\":8", "\"num_key_value_heads\":5");
    defer a.free(ragged);
    try testing.expectError(error.Yue2ConfigInvalid, parseConfig(a, ragged));
    try testing.expectError(error.Yue2ConfigInvalid, parseConfig(a, "{}"));
}

fn flatScores(a: std.mem.Allocator, fill: f32) ![]f32 {
    const s = try a.alloc(f32, VOCAB);
    @memset(s, fill);
    return s;
}

test "yue2 sampler: temperature 0 is the argmax of the phase's ids, never an id outside it" {
    const a = testing.allocator;
    const scores = try flatScores(a, -1);
    defer a.free(scores);
    scores[EOD + 5] = 100; // outside the ABC phase's text ids
    scores[777] = 3;
    var smp = Sampler.init(a, 1);
    defer smp.deinit();
    const s = Sampling{ .temperature = 0, .repetition_penalty = 1, .min_tokens = 0 };
    try testing.expectEqual(@as(u32, 777), try smp.pick(scores, s, &.{}, 0, .abc, 1));
}

test "yue2 sampler: the end marker waits for min_tokens, then can win" {
    const a = testing.allocator;
    var smp = Sampler.init(a, 1);
    defer smp.deinit();
    const s = Sampling{ .temperature = 0, .repetition_penalty = 1, .min_tokens = 10 };
    const early = try flatScores(a, -1);
    defer a.free(early);
    early[MUSIC_END] = 50;
    early[CODEC_OFFSET + 9] = 1;
    try testing.expectEqual(@as(u32, CODEC_OFFSET + 9), try smp.pick(early, s, &.{}, 9, .semantic, 1));
    const late = try flatScores(a, -1);
    defer a.free(late);
    late[MUSIC_END] = 50;
    late[CODEC_OFFSET + 9] = 1;
    try testing.expectEqual(MUSIC_END, try smp.pick(late, s, &.{}, 10, .semantic, 1));
}

test "yue2 sampler: the window penalty moves a repeated id by penalty^count" {
    const a = testing.allocator;
    var smp = Sampler.init(a, 1);
    defer smp.deinit();
    const s = Sampling{ .temperature = 0, .repetition_penalty = 2, .penalty_window = 4, .min_tokens = 0 };
    const hist = [_]u32{ CODEC_OFFSET + 1, CODEC_OFFSET + 1 };
    const scores = try flatScores(a, -9);
    defer a.free(scores);
    scores[CODEC_OFFSET + 1] = 3.9; // /4 -> 0.975
    scores[CODEC_OFFSET + 2] = 1;
    try testing.expectEqual(@as(u32, CODEC_OFFSET + 2), try smp.pick(scores, s, &hist, 0, .semantic, 1));
    try testing.expectApproxEqAbs(@as(f32, 0.975), scores[CODEC_OFFSET + 1], 1e-6);
    // Outside the window the history no longer counts.
    const old = [_]u32{ CODEC_OFFSET + 1, 9, 9, 9, 9 };
    scores[CODEC_OFFSET + 1] = 3.9;
    try testing.expectEqual(@as(u32, CODEC_OFFSET + 1), try smp.pick(scores, s, &old, 0, .semantic, 1));
}

test "yue2 sampler: top-k and the nucleus bound the draw, a seed repeats it" {
    const a = testing.allocator;
    const s = Sampling{ .temperature = 1, .top_p = 0.5, .top_k = 3, .repetition_penalty = 1, .min_tokens = 0 };
    // `min_tokens == 0`, `repetition_penalty == 1`, `temperature == 1` leaves `scores` unmodified.
    const scores = try flatScores(a, -20);
    defer a.free(scores);
    // Probabilities ~ 0.64 / 0.24 / 0.09 / ...: top_p 0.5 keeps only the first.
    scores[100] = 2;
    scores[101] = 1;
    scores[102] = 0;
    scores[103] = -1;
    var smp = Sampler.init(a, 0);
    defer smp.deinit();
    var smp2 = Sampler.init(a, 0);
    defer smp2.deinit();
    var seen = [_]u32{ 0, 0, 0, 0 };
    var prev: ?u32 = null;
    for (0..200) |seed| {
        smp.prng = .init(seed);
        const t = try smp.pick(scores, s, &.{}, 0, .abc, 1);
        seen[@min(t - 100, 3)] += 1;
        // The same seed draws the same id.
        smp2.prng = .init(seed);
        try testing.expectEqual(t, try smp2.pick(scores, s, &.{}, 0, .abc, 1));
        prev = t;
    }
    try testing.expectEqual(@as(u32, 200), seen[0]);
    // Without the nucleus the top-3 all show up, and the fourth never does.
    var wide = [_]u32{ 0, 0, 0, 0 };
    for (0..400) |seed| {
        smp.prng = .init(seed);
        const t = try smp.pick(scores, .{ .temperature = 1, .top_p = 1, .top_k = 3, .repetition_penalty = 1, .min_tokens = 0 }, &.{}, 0, .abc, 1);
        wide[@min(t - 100, 3)] += 1;
    }
    try testing.expect(wide[0] > 0 and wide[1] > 0 and wide[2] > 0);
    try testing.expectEqual(@as(u32, 0), wide[3]);
}

test "yue2 sampler: top-k keeps every id tied with the k-th score" {
    const a = testing.allocator;
    const scores = try flatScores(a, -20);
    defer a.free(scores);
    scores[10] = 1;
    scores[11] = 1;
    scores[12] = 1;
    var smp = Sampler.init(a, 3);
    defer smp.deinit();
    _ = try smp.pick(scores, .{ .temperature = 1, .top_p = 1, .top_k = 1, .repetition_penalty = 1, .min_tokens = 0 }, &.{}, 0, .abc, 1);
    try testing.expectEqual(@as(usize, 3), smp.keep.items.len);
}

test "yue2 sampling bounds: a nonsense knob is not valid" {
    try testing.expect((Sampling{}).valid());
    try testing.expect(ABC_SAMPLING.valid());
    try testing.expect(!(Sampling{ .top_p = 0 }).valid());
    try testing.expect(!(Sampling{ .temperature = -1 }).valid());
    try testing.expect(!(Sampling{ .penalty_window = 0 }).valid());
    try testing.expect(!(Sampling{ .min_tokens = 10, .max_tokens = 5 }).valid());
    try testing.expect(!(Sampling{ .top_k = 0 }).valid());
}

fn envPath(env: [*:0]const u8) ![]const u8 {
    return std.mem.span(std.c.getenv(env) orelse return error.SkipZigTest);
}

fn readRaw(comptime T: type, a: std.mem.Allocator, env: [*:0]const u8) ![]T {
    const path = try envPath(env);
    const io = std.Io.Threaded.global_single_threaded.io();
    const f = try std.Io.Dir.openFileAbsolute(io, path, .{});
    defer f.close(io);
    var rb: [4096]u8 = undefined;
    var rs = f.reader(io, &rb);
    const bytes = try rs.interface.allocRemaining(a, .limited(1 << 30));
    defer a.free(bytes);
    const out = try a.alloc(T, bytes.len / @sizeOf(T));
    @memcpy(std.mem.sliceAsBytes(out), bytes[0 .. out.len * @sizeOf(T)]);
    return out;
}

fn testEngine() !*Engine {
    return Engine.load(std.Io.Threaded.global_single_threaded.io(), testing.allocator, std.mem.span(std.c.getenv("YUE2_TEST_MODEL") orelse return error.SkipZigTest));
}

fn toIds(a: std.mem.Allocator, raw: []const i32) ![]u32 {
    const out = try a.alloc(u32, raw.len);
    for (raw, out) |r, *o| o.* = @intCast(r);
    return out;
}

/// A logit row matters through its softmax, which a constant shift (bf16 rounding moves the whole
/// background by an ulp) does not change: same argmax and a small KL from the reference.
fn expectLogits(arr: A, ref: []const f32, label: []const u8) !void {
    var g = Graph.init(testing.allocator, mlx.mlx_default_gpu_stream_new());
    defer g.deinit();
    const flat = try g.contiguous(try g.astype(arr, .float32));
    try ops.eval(flat);
    try testing.expectEqual(ref.len, mlx.mlx_array_size(flat));
    const d = mlx.mlx_array_data_float32(flat) orelse return error.NoData;
    var lse_r: f64 = 0;
    var lse_m: f64 = 0;
    var top_r: usize = 0;
    var top_m: usize = 0;
    for (ref, 0..) |r, i| {
        try testing.expect(std.math.isFinite(d[i]));
        lse_r += @exp(@as(f64, r));
        lse_m += @exp(@as(f64, d[i]));
        if (r > ref[top_r]) top_r = i;
        if (d[i] > d[top_m]) top_m = i;
    }
    lse_r = @log(lse_r);
    lse_m = @log(lse_m);
    var kl: f64 = 0;
    for (ref, 0..) |r, i| {
        const lp = @as(f64, r) - lse_r;
        kl += @exp(lp) * (lp - (@as(f64, d[i]) - lse_m));
    }
    std.debug.print("[yue2-test] {s}: KL {e:.2} argmax ref {d} mine {d}\n", .{ label, kl, top_r, top_m });
    try testing.expectEqual(top_r, top_m);
    try testing.expect(kl < 2e-3);
}

/// Cosine AND scale: a concatenated tensor can match in direction while off in norm.
fn expectParity(arr: A, ref: []const f32, min_cos: f64, label: []const u8) !void {
    var g = Graph.init(testing.allocator, mlx.mlx_default_gpu_stream_new());
    defer g.deinit();
    const flat = try g.contiguous(try g.astype(arr, .float32));
    try ops.eval(flat);
    try testing.expectEqual(ref.len, mlx.mlx_array_size(flat));
    const d = mlx.mlx_array_data_float32(flat) orelse return error.NoData;
    var dot: f64 = 0;
    var na: f64 = 0;
    var nb: f64 = 0;
    for (ref, 0..) |r, i| {
        try testing.expect(std.math.isFinite(d[i]));
        dot += @as(f64, d[i]) * r;
        na += @as(f64, d[i]) * d[i];
        nb += @as(f64, r) * r;
    }
    const cos = dot / (@sqrt(na) * @sqrt(nb));
    const rms = @sqrt(na / nb);
    std.debug.print("[yue2-test] {s}: cos {d:.6} rms_ratio {d:.4}\n", .{ label, cos, rms });
    try testing.expect(cos >= min_cos);
    try testing.expect(rms > 0.97 and rms < 1.03);
}

test "yue2 tokenizer: the tiktoken ranks encode like the reference" {
    const a = testing.allocator;
    const e = try testEngine();
    defer e.deinit();
    const io = std.Io.Threaded.global_single_threaded.io();
    const text = try readFile(io, a, std.fs.path.dirname(try envPath("YUE2_TOK_TEXT")).?, std.fs.path.basename(try envPath("YUE2_TOK_TEXT")));
    defer a.free(text);
    const want = try readRaw(i32, a, "YUE2_TOK_IDS");
    defer a.free(want);
    const got = try e.textIds(a, text);
    defer a.free(got);
    const want_ids = try toIds(a, want);
    defer a.free(want_ids);
    try testing.expectEqualSlices(u32, want_ids, got);
}

test "yue2 AR path: prefill and a cached decode step match the reference logits" {
    const a = testing.allocator;
    const e = try testEngine();
    defer e.deinit();
    const raw = try readRaw(i32, a, "YUE2_AR_PREFIX");
    defer a.free(raw);
    const prefix = try toIds(a, raw);
    defer a.free(prefix);
    const nxt_raw = try readRaw(i32, a, "YUE2_AR_NEXT");
    defer a.free(nxt_raw);
    const ref0 = try readRaw(f32, a, "YUE2_AR_LOGITS0");
    defer a.free(ref0);
    const ref1 = try readRaw(f32, a, "YUE2_AR_LOGITS1");
    defer a.free(ref1);

    var g = Graph.init(a, e.s);
    defer g.deinit();
    var kv = try Kv.init(&g, e.cfg, prefix.len + 4);
    defer kv.deinit();
    const l0 = try e.arForward(&g, prefix, &kv);
    try expectLogits(l0, ref0, "ar prefill logits");
    const l1 = try e.arForward(&g, &.{@intCast(nxt_raw[0])}, &kv);
    try expectLogits(l1, ref1, "ar cached decode logits");
}

test "yue2 NAR path: velocity and the seeded 4-step solve match the reference" {
    const a = testing.allocator;
    const e = try testEngine();
    defer e.deinit();
    const ar_raw = try readRaw(i32, a, "YUE2_NAR_AR");
    defer a.free(ar_raw);
    const ar_ids = try toIds(a, ar_raw);
    defer a.free(ar_ids);
    const state_f = try readRaw(f32, a, "YUE2_NAR_STATE");
    defer a.free(state_f);
    const ref_v = try readRaw(f32, a, "YUE2_NAR_V");
    defer a.free(ref_v);

    var g = Graph.init(a, e.s);
    defer g.deinit();
    const ar_kv = try a.alloc(ArKv, e.cfg.layers);
    defer a.free(ar_kv);
    const built = try e.arPrefillKv(&g, ar_ids, ar_kv);
    const state = try g.astype(try g.fromSlice(f32, state_f, &.{ 24, LATENT_DIM }), .bfloat16);
    const v = try e.velocity(&g, state, 1.0986123, ar_kv[0..built], @intCast(ar_ids.len));
    try expectParity(v, ref_v, 0.998, "nar velocity");

    const plen = try readRaw(i32, a, "YUE2_NAR_PREFIX_LEN");
    defer a.free(plen);
    const codec_raw = try readRaw(i32, a, "YUE2_NAR_CODEC");
    defer a.free(codec_raw);
    const codec = try toIds(a, codec_raw);
    defer a.free(codec);
    const ref_lat = try readRaw(f32, a, "YUE2_NAR_LAT");
    defer a.free(ref_lat);
    const lat = try e.synthesize(&g, ar_ids[0..@intCast(plen[0])], codec, 7, 4, null);
    try expectParity(lat, ref_lat, 0.995, "nar 4-step latents");
}

test "yue2 VAE: two tiles of random latents decode like the reference" {
    const a = testing.allocator;
    const e = try testEngine();
    defer e.deinit();
    const lat_f = try readRaw(f32, a, "YUE2_VAE_LAT");
    defer a.free(lat_f);
    const ref = try readRaw(f32, a, "YUE2_VAE_AUDIO");
    defer a.free(ref);
    var g = Graph.init(a, e.s);
    defer g.deinit();
    const z = try g.fromSlice(f32, lat_f, &.{ @intCast(lat_f.len / @as(usize, LATENT_DIM)), LATENT_DIM });
    const pcm = try e.decodeLatents(a, z, e.decodeCore(), null);
    defer a.free(pcm);
    try testing.expectEqual(ref.len, pcm.len);
    var dot: f64 = 0;
    var na: f64 = 0;
    var nb: f64 = 0;
    for (ref, pcm) |r, p| {
        const rc: f64 = std.math.clamp(r, -1, 1);
        const pc: f64 = std.math.clamp(p, -1, 1);
        dot += rc * pc;
        na += pc * pc;
        nb += rc * rc;
    }
    const cos = dot / (@sqrt(na) * @sqrt(nb));
    std.debug.print("[yue2-test] vae tiles: cos {d:.6} rms_ratio {d:.4}\n", .{ cos, @sqrt(na / nb) });
    // This build's NAX f32 convs round to TF32: a uniform 0.4% gain, error 40 dB under the signal.
    // `MLX_ENABLE_TF32=0` makes the same decode match to cos 1.000000.
    try testing.expect(cos > 0.9999);
    try testing.expectApproxEqRel(@as(f64, 1), @sqrt(na / nb), 0.01);
}

test "yue2 VAE: a 44 s decode stays under 2 GiB of transient and hands its buffers back" {
    const a = testing.allocator;
    const e = try testEngine();
    defer e.deinit();
    const frames = 1100;
    const lat = try a.alloc(f32, frames * LATENT_DIM);
    defer a.free(lat);
    var prng = std.Random.DefaultPrng.init(7);
    for (lat) |*v| v.* = prng.random().floatNorm(f32);
    var g = Graph.init(a, e.s);
    defer g.deinit();
    const z = try g.fromSlice(f32, lat, &.{ frames, LATENT_DIM });
    try ops.eval(z);
    _ = mlx.mlx_clear_cache();
    _ = mlx.mlx_reset_peak_memory();
    var before: usize = 0;
    _ = mlx.mlx_get_active_memory(&before);
    const pcm = try e.decodeLatents(a, z, e.decodeCore(), null);
    defer a.free(pcm);
    var peak: usize = 0;
    var cached: usize = 0;
    _ = mlx.mlx_get_peak_memory(&peak);
    _ = mlx.mlx_get_cache_memory(&cached);
    std.debug.print("[yue2-test] vae decode: transient {d} MB, cache after {d} MB\n", .{ (peak - before) >> 20, cached >> 20 });
    try testing.expect(peak - before < 2 << 30);
    try testing.expect(cached < 256 << 20);
}

test "yue2 VAE: the decode tile size never changes the audio" {
    const a = testing.allocator;
    const e = try testEngine();
    defer e.deinit();
    const frames = 1100;
    const lat = try a.alloc(f32, frames * LATENT_DIM);
    defer a.free(lat);
    var prng = std.Random.DefaultPrng.init(11);
    for (lat) |*v| v.* = prng.random().floatNorm(f32);
    var g = Graph.init(a, e.s);
    defer g.deinit();
    const z = try g.fromSlice(f32, lat, &.{ frames, LATENT_DIM });
    const pack = try e.decodeLatents(a, z, e.vae_parsed.value.decode_core_frames, null);
    defer a.free(pack);
    const ours = try e.decodeLatents(a, z, e.decodeCore(), null);
    defer a.free(ours);
    try testing.expect(e.decodeCore() < e.vae_parsed.value.decode_core_frames);
    try testing.expectEqual(pack.len, ours.len);
    var worst: f32 = 0;
    var peak: f32 = 0;
    for (pack, ours) |p, o| {
        worst = @max(worst, @abs(p - o));
        peak = @max(peak, @abs(p));
    }
    std.debug.print("[yue2-test] vae tile size: max |diff| {e} of peak {d:.3}\n", .{ worst, peak });
    try testing.expect(worst <= peak * 1e-4);
}

// The Scope forwards the Graph port must equal bit for bit (they go when Scope does).

const Scope = scope_mod.Scope;

const legacy = struct {
    const ScopeKv = struct {
        ks: []A,
        vs: []A,
        len: c_int = 0,

        fn init(a: std.mem.Allocator, sc: *Scope, cfg: Cfg, cap: usize) !ScopeKv {
            const ks = try a.alloc(A, cfg.layers);
            errdefer a.free(ks);
            const vs = try a.alloc(A, cfg.layers);
            errdefer a.free(vs);
            const shape = [_]c_int{ 1, cfg.kv_heads, @intCast(cap), cfg.hd };
            for (ks, vs) |*k, *v| {
                k.* = sc.out(try sc.zeros(&shape, .bfloat16));
                v.* = sc.out(try sc.zeros(&shape, .bfloat16));
            }
            return .{ .ks = ks, .vs = vs };
        }

        fn deinit(self: *ScopeKv, a: std.mem.Allocator) void {
            for (self.ks) |k| _ = mlx.mlx_array_free(k);
            for (self.vs) |v| _ = mlx.mlx_array_free(v);
            a.free(self.ks);
            a.free(self.vs);
        }

        fn write(self: *ScopeKv, sc: *Scope, buf: *A, new: A) !void {
            const sh = mlx.getShape(buf.*);
            const t = mlx.getShape(new)[2];
            const start = [_]c_int{ 0, 0, self.len, 0 };
            const stop = [_]c_int{ sh[0], sh[1], self.len + t, sh[3] };
            const o = sc.out(try sc.sliceUpdate(buf.*, new, &start, &stop));
            _ = mlx.mlx_array_free(buf.*);
            buf.* = o;
        }
    };

    fn qkv(self: *const Engine, sc: *Scope, p: *const Path, x: A, offset: c_int) !struct { q: A, k: A, v: A } {
        const c = self.cfg;
        const h = try sc.rms(x, p.ln, c.eps);
        const q = try sc.rms(try sc.heads(try p.q.forward(sc, h), c.heads, c.hd), p.qn, c.eps);
        const k = try sc.rms(try sc.heads(try p.k.forward(sc, h), c.kv_heads, c.hd), p.kn, c.eps);
        return .{
            .q = try sc.ropeAt(q, c.hd, c.rope_theta, offset),
            .k = try sc.ropeAt(k, c.hd, c.rope_theta, offset),
            .v = try sc.heads(try p.v.forward(sc, h), c.kv_heads, c.hd),
        };
    }

    fn finish(self: *const Engine, sc: *Scope, p: *const Path, x: A, attn: A) !A {
        const h = try sc.add(x, try p.o.forward(sc, try sc.merge(attn)));
        const m = try sc.rms(h, p.mlp_ln, self.cfg.eps);
        const gu = try sc.mul(try sc.silu(try p.gate.forward(sc, m)), try p.up.forward(sc, m));
        return sc.add(h, try p.down.forward(sc, gu));
    }

    fn embedIds(self: *const Engine, sc: *Scope, ids: []const u32) !A {
        const i32s = try sc.a.alloc(i32, ids.len);
        defer sc.a.free(i32s);
        for (ids, i32s) |id, *o| o.* = @intCast(id);
        const rows = try sc.take(self.embed, try sc.fromI32(i32s, &.{@intCast(ids.len)}));
        return sc.reshape(rows, &.{ 1, @intCast(ids.len), self.cfg.hidden });
    }

    fn arForward(self: *Engine, a: std.mem.Allocator, ids: []const u32, kv: *ScopeKv) !A {
        var sc0 = Scope.init(a, self.s);
        defer sc0.deinit();
        var x = sc0.out(try embedIds(self, &sc0, ids));
        defer _ = mlx.mlx_array_free(x);
        const t: c_int = @intCast(ids.len);
        const prefill = t > 1;
        for (self.layers, 0..) |*l, li| {
            var sc = Scope.init(a, self.s);
            defer sc.deinit();
            const r = try qkv(self, &sc, &l.ar, x, kv.len);
            try kv.write(&sc, &kv.ks[li], r.k);
            try kv.write(&sc, &kv.vs[li], r.v);
            const kview = try sc.slice(kv.ks[li], 2, 0, kv.len + t);
            const vview = try sc.slice(kv.vs[li], 2, 0, kv.len + t);
            const attn = try sc.sdpaMode(r.q, kview, vview, self.scale(), if (prefill) "causal" else "");
            const next = sc.out(try finish(self, &sc, &l.ar, x, attn));
            _ = mlx.mlx_array_free(x);
            x = next;
            if (prefill) try mlx.check(mlx.mlx_array_eval(x));
        }
        kv.len += t;
        const last = try sc0.rms(try sc0.slice(x, 1, t - 1, t), self.norm, self.cfg.eps);
        return sc0.out(try sc0.reshape(try self.lm_head.forward(&sc0, last), &.{@intCast(VOCAB)}));
    }

    fn generateTokens(self: *Engine, a: std.mem.Allocator, prefix: []const u32, negative: ?[]const u32, cfg_scale: f32, s: Sampling, phase: Phase, seed: u64, top_p_floor: usize) !Engine.Generated {
        var sc = Scope.init(a, self.s);
        defer sc.deinit();
        var kvs: [2]ScopeKv = undefined;
        const n_kv: usize = if (negative != null) 2 else 1;
        const lens = [2]usize{ prefix.len, if (negative) |n| n.len else 0 };
        var made: usize = 0;
        defer for (kvs[0..made]) |*k| k.deinit(a);
        for (0..n_kv) |i| {
            kvs[i] = try ScopeKv.init(a, &sc, self.cfg, lens[i] + s.max_tokens);
            made += 1;
        }
        var sampler = Sampler.init(a, seed);
        defer sampler.deinit();
        var history: std.ArrayList(u32) = .empty;
        errdefer history.deinit(a);
        const host = try a.alloc(f32, VOCAB);
        defer a.free(host);
        var feed: [2][]const u32 = .{ prefix, negative orelse &.{} };
        var eos = false;
        var step: u32 = 0;
        while (step < s.max_tokens) : (step += 1) {
            var step_sc = Scope.init(a, self.s);
            defer step_sc.deinit();
            const cond = try step_sc.keep(try arForward(self, a, feed[0], &kvs[0]));
            var logits = cond;
            if (n_kv == 2) {
                const uncond = try step_sc.keep(try arForward(self, a, feed[1], &kvs[1]));
                logits = try step_sc.add(uncond, try step_sc.mulLike(try step_sc.sub(cond, uncond), cfg_scale));
            }
            const f = try step_sc.astype(logits, .float32);
            try mlx.check(mlx.mlx_array_eval(f));
            @memcpy(host, (mlx.mlx_array_data_float32(f) orelse return error.NoData)[0..VOCAB]);
            const token = try sampler.pick(host, s, history.items, step, phase, top_p_floor);
            if (token == phase.end()) {
                eos = true;
                break;
            }
            try history.append(a, token);
            feed = .{ history.items[history.items.len - 1 ..], history.items[history.items.len - 1 ..] };
        }
        return .{ .ids = try history.toOwnedSlice(a), .truncated = !eos };
    }

    fn arPrefillKv(self: *Engine, a: std.mem.Allocator, ids: []const u32, out: []ArKv) !usize {
        var sc0 = Scope.init(a, self.s);
        defer sc0.deinit();
        var x = sc0.out(try embedIds(self, &sc0, ids));
        defer _ = mlx.mlx_array_free(x);
        var made: usize = 0;
        errdefer for (out[0..made]) |kv| {
            _ = mlx.mlx_array_free(kv.k);
            _ = mlx.mlx_array_free(kv.v);
        };
        for (self.layers, out) |*l, *slot| {
            var sc = Scope.init(a, self.s);
            defer sc.deinit();
            const r = try qkv(self, &sc, &l.ar, x, 0);
            const attn = try sc.sdpaMode(r.q, r.k, r.v, self.scale(), "causal");
            const next = sc.out(try finish(self, &sc, &l.ar, x, attn));
            slot.* = .{ .k = sc.out(r.k), .v = sc.out(r.v) };
            made += 1;
            _ = mlx.mlx_array_free(x);
            x = next;
            try mlx.check(mlx.mlx_array_eval(x));
            try mlx.check(mlx.mlx_array_eval(slot.k));
            try mlx.check(mlx.mlx_array_eval(slot.v));
        }
        return made;
    }

    fn velocity(self: *Engine, a: std.mem.Allocator, state: A, raw_t: f32, ar_kv: []const ArKv, ar_len: c_int) !A {
        var sc0 = Scope.init(a, self.s);
        defer sc0.deinit();
        const frames = mlx.getShape(state)[0];
        const n = frames + 2;
        const t = try sc0.sigmoid(try sc0.astype(try sc0.scalar(raw_t), mlx.mlx_array_dtype(state)));
        const x0 = try self.vae2llm.forward(&sc0, try sc0.reshape(try sc0.padAxis(state, 0, 1, 1), &.{ 1, n, LATENT_DIM }));
        const temb = try timeEmbedding(self, &sc0, t, mlx.mlx_array_dtype(state));
        var x = sc0.out(try sc0.add(try sc0.add(x0, temb), try sc0.slice(self.pos_embed, 0, 0, n)));
        defer _ = mlx.mlx_array_free(x);
        for (self.layers, ar_kv) |*l, kv| {
            var sc = Scope.init(a, self.s);
            defer sc.deinit();
            const r = try qkv(self, &sc, &l.nar, x, ar_len);
            const attn = try sc.sdpaMode(r.q, try sc.concat(&.{ kv.k, r.k }, 2), try sc.concat(&.{ kv.v, r.v }, 2), self.scale(), "");
            const next = sc.out(try finish(self, &sc, &l.nar, x, attn));
            _ = mlx.mlx_array_free(x);
            x = next;
            try mlx.check(mlx.mlx_array_eval(x));
        }
        const v = try self.llm2vae.forward(&sc0, try sc0.rms(x, self.norm, self.cfg.eps));
        return sc0.out(try sc0.reshape(try sc0.slice(v, 1, 1, n - 1), &.{ frames, LATENT_DIM }));
    }

    fn timeEmbedding(self: *Engine, sc: *Scope, t: A, dt: mlx.mlx_dtype) !A {
        var freqs: [TIME_FREQ / 2]f32 = undefined;
        for (&freqs, 0..) |*f, i| f.* = @exp(-@log(@as(f32, 10000)) * @as(f32, @floatFromInt(i)) / (TIME_FREQ / 2));
        const args = try sc.mul(try sc.reshape(try sc.astype(t, .float32), &.{ 1, 1 }), try sc.fromF32(&freqs, &.{ 1, TIME_FREQ / 2 }));
        const emb = try sc.astype(try sc.concat(&.{ try sc.cos(args), try sc.sin(args) }, -1), dt);
        const h = try self.time_fc2.forward(sc, try sc.silu(try self.time_fc1.forward(sc, emb)));
        return sc.reshape(h, &.{ 1, 1, self.cfg.hidden });
    }

    fn synthesize(self: *Engine, a: std.mem.Allocator, prefix: []const u32, codec: []const u32, seed: u64, steps: u32) !A {
        var sc = Scope.init(a, self.s);
        defer sc.deinit();
        const key = try sc.keep(blk: {
            var k = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_random_key(&k, seed));
            break :blk k;
        });
        const frames: c_int = @intCast(codec.len);
        var noise = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_random_normal(&noise, &[_]c_int{ frames, LATENT_DIM }, 2, .float32, 0, 1, key, self.s));
        _ = try sc.keep(noise);
        const size = chunkSize(prefix.len);
        if (codec.len == 0 or size == 0) return error.NoAcousticContext;
        const n_chunks = (codec.len + size - 1) / size;
        var pieces = try a.alloc(A, n_chunks);
        defer a.free(pieces);
        var made: usize = 0;
        defer for (pieces[0..made]) |p| {
            _ = mlx.mlx_array_free(p);
        };
        const dt = 1.0 / @as(f32, @floatFromInt(steps));
        var start: usize = 0;
        while (start < codec.len) : (start += size) {
            const stop = @min(start + size, codec.len);
            const ar_ids = try a.alloc(u32, prefix.len + (stop - start) + 1);
            defer a.free(ar_ids);
            @memcpy(ar_ids[0..prefix.len], prefix);
            for (codec[start..stop], ar_ids[prefix.len..][0 .. stop - start]) |c, *o| o.* = c + CODEC_OFFSET;
            ar_ids[ar_ids.len - 1] = MUSIC_END;
            const ar_kv = try a.alloc(ArKv, self.cfg.layers);
            defer a.free(ar_kv);
            const built = try arPrefillKv(self, a, ar_ids, ar_kv);
            defer for (ar_kv[0..built]) |kv| {
                _ = mlx.mlx_array_free(kv.k);
                _ = mlx.mlx_array_free(kv.v);
            };
            _ = mlx.mlx_clear_cache();
            var state = sc.out(try sc.astype(try sc.slice(noise, 0, @intCast(start), @intCast(stop)), .bfloat16));
            defer _ = mlx.mlx_array_free(state);
            const ar_len: c_int = @intCast(ar_ids.len);
            for (0..steps) |si| {
                var st = Scope.init(a, self.s);
                defer st.deinit();
                const t = flowTime(@intCast(si), steps);
                const v1 = try st.keep(try velocity(self, a, state, logitTime(t), ar_kv[0..built], ar_len));
                const mid = try st.sub(state, try st.mulLike(v1, dt / 2));
                const v2 = try st.keep(try velocity(self, a, mid, logitTime(t - dt / 2), ar_kv[0..built], ar_len));
                const next = st.out(try st.sub(state, try st.mulLike(v2, dt)));
                try mlx.check(mlx.mlx_array_eval(next));
                _ = mlx.mlx_array_free(state);
                state = next;
            }
            pieces[made] = sc.out(try sc.astype(state, .float32));
            made += 1;
        }
        return sc.out(try sc.concat(pieces[0..made], 0));
    }

    fn snake(self: *const Engine, sc: *Scope, x: A, comptime fmt: []const u8, args: anytype) !A {
        var t = Scope.init(sc.a, sc.s);
        defer t.deinit();
        const alpha = try t.exp(try self.vaeW(fmt ++ ".alpha", args));
        const beta = try t.exp(try self.vaeW(fmt ++ ".beta", args));
        const sn = try t.sin(try t.mul(x, alpha));
        return sc.keep(t.out(try t.add(x, try t.div(try t.mul(sn, sn), try t.addS(beta, 1e-9)))));
    }

    fn conv(self: *const Engine, sc: *Scope, x: A, comptime fmt: []const u8, args: anytype, padding: c_int, dilation: c_int) !A {
        const y = try sc.conv1d(x, try self.vaeW(fmt ++ ".weight", args), 1, padding, dilation);
        var buf: [160]u8 = undefined;
        const bias = self.vw.get(try std.fmt.bufPrint(&buf, fmt ++ ".bias", args)) orelse return y;
        return sc.add(y, bias);
    }

    fn resUnit(self: *const Engine, sc: *Scope, x: A, block: usize, unit: usize, dilation: c_int) !A {
        var t = Scope.init(sc.a, sc.s);
        defer t.deinit();
        const a1 = try snake(self, &t, x, "layers.{d}.layers.{d}.layers.0", .{ block, unit });
        const c1 = try conv(self, &t, a1, "layers.{d}.layers.{d}.layers.1", .{ block, unit }, 3 * dilation, dilation);
        const a2 = try snake(self, &t, c1, "layers.{d}.layers.{d}.layers.2", .{ block, unit });
        return sc.keep(t.out(try t.add(x, try conv(self, &t, a2, "layers.{d}.layers.{d}.layers.3", .{ block, unit }, 0, 1))));
    }

    fn advance(prev: A, next: A) !A {
        errdefer _ = mlx.mlx_array_free(next);
        try mlx.check(mlx.mlx_array_eval(next));
        _ = mlx.mlx_array_free(prev);
        _ = mlx.mlx_clear_cache();
        return next;
    }

    fn decodeWindow(self: *const Engine, a: std.mem.Allocator, z: A) !A {
        const d = self.vae_parsed.value.decoder_config;
        var sc0 = Scope.init(a, self.s);
        defer sc0.deinit();
        var h = sc0.out(try conv(self, &sc0, z, "layers.0", .{}, 3, 1));
        defer _ = mlx.mlx_array_free(h);
        const n = d.strides.len;
        for (0..n) |bi| {
            const stride = d.strides[n - 1 - bi];
            const li = bi + 1;
            {
                var sc = Scope.init(a, self.s);
                defer sc.deinit();
                const y = try snake(self, &sc, h, "layers.{d}.layers.0", .{li});
                const up = try sc.convT1d(y, try self.vaeW("layers.{d}.layers.1.weight", .{li}), stride, @divTrunc(stride + 1, 2));
                h = try advance(h, sc.out(try sc.add(up, try self.vaeW("layers.{d}.layers.1.bias", .{li}))));
            }
            inline for (.{ .{ 2, 1 }, .{ 3, 3 }, .{ 4, 9 } }) |u| {
                var sc = Scope.init(a, self.s);
                defer sc.deinit();
                h = try advance(h, sc.out(try resUnit(self, &sc, h, li, u[0], u[1])));
            }
        }
        const a1 = try snake(self, &sc0, h, "layers.{d}", .{n + 1});
        return sc0.out(try conv(self, &sc0, a1, "layers.{d}", .{n + 2}, 3, 1));
    }

    fn decodeLatents(self: *const Engine, a: std.mem.Allocator, latents: A, core: usize) ![]f32 {
        const d = self.vae_parsed.value.decoder_config;
        const vf = self.vae_parsed.value;
        const frames: usize = @intCast(mlx.getShape(latents)[0]);
        const hop = hopOf(d.strides);
        const total = decodedLen(d.strides, frames);
        const out = try a.alloc(f32, total * 2);
        errdefer a.free(out);
        var start: usize = 0;
        while (start < frames) : (start += core) {
            defer _ = mlx.mlx_clear_cache();
            const end = @min(frames, start + core);
            const left = start -| vf.decode_halo_frames;
            const right = @min(frames, end + vf.decode_halo_frames);
            var sc = Scope.init(a, self.s);
            defer sc.deinit();
            const z = try sc.reshape(try sc.slice(latents, 0, @intCast(left), @intCast(right)), &.{ 1, @intCast(right - left), LATENT_DIM });
            const audio = try decodeWindow(self, a, z);
            defer _ = mlx.mlx_array_free(audio);
            var flat = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(flat);
            try mlx.check(mlx.mlx_contiguous(&flat, audio, false, self.s));
            try mlx.check(mlx.mlx_array_eval(flat));
            const data = mlx.mlx_array_data_float32(flat) orelse return error.NoData;
            const crop = (start - left) * hop;
            const take = @min(end * hop, total) - start * hop;
            @memcpy(out[start * hop * 2 ..][0 .. take * 2], data[crop * 2 ..][0 .. take * 2]);
        }
        return out;
    }
};

const expectBitEqual = ops.expectBitEqual;

/// A tiny random-weight engine on the CPU stream: bf16 trunk with a 4-bit q_proj and lm_head,
/// bf16 snake parameters, f32 convs.
const Fixture = struct {
    e: *Engine,
    src: Graph,
    rng: u64 = 1,

    const VAE_JSON =
        \\{"decoder_config":{"strides":[2,3],"latent_dim":64},"decode_core_frames":4,"decode_halo_frames":2}
    ;

    fn init(a: std.mem.Allocator) !Fixture {
        const s = mlx.mlx_default_cpu_stream_new();
        const e = try a.create(Engine);
        e.* = .{
            .allocator = a,
            .s = s,
            .cfg = .{ .hidden = 64, .layers = 2, .heads = 2, .kv_heads = 1, .hd = 32, .ffn = 96, .eps = 1e-6, .rope_theta = 1e6, .max_latent_frames = 64 },
            .gen = .{},
            .vae_parsed = try std.json.parseFromSlice(VaeFile, a, VAE_JSON, .{ .ignore_unknown_fields = true }),
            .w = Weights.init(a),
            .vw = Weights.init(a),
            .tok = undefined,
            .layers = try a.alloc(Layer, 2),
            .embed = .{},
            .norm = .{},
            .lm_head = undefined,
            .llm2vae = undefined,
            .vae2llm = undefined,
            .time_fc1 = undefined,
            .time_fc2 = undefined,
            .pos_embed = .{},
        };
        var fx = Fixture{ .e = e, .src = .init(a, s) };
        try fx.fill();
        try e.resolve();
        return fx;
    }

    fn deinit(fx: *Fixture) void {
        const e = fx.e;
        e.deinitFast();
        e.allocator.free(e.layers);
        e.w.deinit();
        e.vw.deinit();
        e.vae_parsed.deinit();
        fx.src.deinit();
        e.allocator.destroy(e);
    }

    fn rand(fx: *Fixture, sh: []const c_int, dt: mlx.mlx_dtype, scale_: f32) !A {
        fx.rng += 1;
        const key = try fx.src.call(mlx.mlx_random_key, .{fx.rng});
        const x = try fx.src.astype(try fx.src.call(mlx.mlx_random_normal, .{ sh.ptr, sh.len, mlx.mlx_dtype.float32, 0, scale_, key }), dt);
        try ops.eval(x);
        return x;
    }

    fn put(fx: *Fixture, w: *Weights, key: []const u8, x: A) !void {
        try w.map.put(try fx.e.allocator.dupe(u8, key), fx.src.escape(x));
    }

    /// `name`.weight (+ `.scales`/`.biases` when `bits` > 0) for an [out, in] projection.
    fn proj(fx: *Fixture, w: *Weights, name: []const u8, out: c_int, in: c_int, bits: c_int) !void {
        var buf: [160]u8 = undefined;
        const dense = try fx.rand(&.{ out, in }, .bfloat16, 0.1);
        if (bits == 0) return fx.put(w, try std.fmt.bufPrint(&buf, "{s}.weight", .{name}), dense);
        var qv = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(qv);
        try mlx.check(mlx.mlx_quantize(&qv, dense, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(bits), "affine", .{}, fx.e.s));
        inline for (.{ "weight", "scales", "biases" }, 0..) |part, i| {
            var x = mlx.mlx_array_new();
            _ = mlx.mlx_vector_array_get(&x, qv, i);
            const owned = try fx.src.adopt(x);
            try ops.eval(owned);
            try fx.put(w, try std.fmt.bufPrint(&buf, "{s}." ++ part, .{name}), owned);
        }
    }

    fn fill(fx: *Fixture) !void {
        const c = fx.e.cfg;
        const w = &fx.e.w;
        const bf = mlx.mlx_dtype.bfloat16;
        var buf: [160]u8 = undefined;
        const paths = .{
            .{ "input_layernorm", "self_attn", "post_attention_layernorm", "mlp", 4 },
            .{ "nar_input_layernorm", "nar_self_attn", "nar_pre_mlp_layernorm", "nar_mlp", 0 },
        };
        for (0..c.layers) |li| inline for (paths) |p| {
            try fx.put(w, try std.fmt.bufPrint(&buf, "model.layers.{d}." ++ p[0] ++ ".weight", .{li}), try fx.rand(&.{c.hidden}, bf, 1));
            try fx.put(w, try std.fmt.bufPrint(&buf, "model.layers.{d}." ++ p[2] ++ ".weight", .{li}), try fx.rand(&.{c.hidden}, bf, 1));
            const at = "model.layers.{d}." ++ p[1];
            try fx.proj(w, try std.fmt.bufPrint(&buf, at ++ ".q_proj", .{li}), c.heads * c.hd, c.hidden, p[4]);
            try fx.proj(w, try std.fmt.bufPrint(&buf, at ++ ".k_proj", .{li}), c.kv_heads * c.hd, c.hidden, 0);
            try fx.proj(w, try std.fmt.bufPrint(&buf, at ++ ".v_proj", .{li}), c.kv_heads * c.hd, c.hidden, 0);
            try fx.proj(w, try std.fmt.bufPrint(&buf, at ++ ".o_proj", .{li}), c.hidden, c.heads * c.hd, 0);
            try fx.put(w, try std.fmt.bufPrint(&buf, at ++ ".q_norm.weight", .{li}), try fx.rand(&.{c.hd}, bf, 1));
            try fx.put(w, try std.fmt.bufPrint(&buf, at ++ ".k_norm.weight", .{li}), try fx.rand(&.{c.hd}, bf, 1));
            const mp = "model.layers.{d}." ++ p[3];
            const ffn: c_int = @intCast(c.ffn);
            try fx.proj(w, try std.fmt.bufPrint(&buf, mp ++ ".gate_proj", .{li}), ffn, c.hidden, 0);
            try fx.proj(w, try std.fmt.bufPrint(&buf, mp ++ ".up_proj", .{li}), ffn, c.hidden, 0);
            try fx.proj(w, try std.fmt.bufPrint(&buf, mp ++ ".down_proj", .{li}), c.hidden, ffn, 0);
        };
        try fx.put(w, "model.embed_tokens.weight", try fx.rand(&.{ @intCast(VOCAB), c.hidden }, bf, 1));
        try fx.put(w, "model.norm.weight", try fx.rand(&.{c.hidden}, bf, 1));
        try fx.proj(w, "lm_head", @intCast(VOCAB), c.hidden, 4);
        try fx.proj(w, "llm2vae", LATENT_DIM, c.hidden, 0);
        try fx.put(w, "llm2vae.bias", try fx.rand(&.{LATENT_DIM}, bf, 0.1));
        try fx.proj(w, "vae2llm", c.hidden, LATENT_DIM, 0);
        try fx.proj(w, "time_embedder.fc1", c.hidden, TIME_FREQ, 0);
        try fx.proj(w, "time_embedder.fc2", c.hidden, c.hidden, 0);
        try fx.put(w, "latent_pos_embed.pe", try fx.rand(&.{ c.max_latent_frames, c.hidden }, bf, 1));

        // VAE: strides [2, 3] → channels 16 → 8 → 8 → stereo.
        const v = &fx.e.vw;
        const f = mlx.mlx_dtype.float32;
        try fx.put(v, "layers.0.weight", try fx.rand(&.{ 16, 7, LATENT_DIM }, f, 0.05));
        const ch = [_]c_int{ 16, 8, 8 };
        const strides = [_]c_int{ 3, 2 };
        for (1..3) |li| {
            const cin = ch[li - 1];
            const cout = ch[li];
            try fx.snakeParams(try std.fmt.bufPrint(&buf, "layers.{d}.layers.0", .{li}), cin);
            try fx.put(v, try std.fmt.bufPrint(&buf, "layers.{d}.layers.1.weight", .{li}), try fx.rand(&.{ cout, 2 * strides[li - 1], cin }, f, 0.2));
            try fx.put(v, try std.fmt.bufPrint(&buf, "layers.{d}.layers.1.bias", .{li}), try fx.rand(&.{cout}, f, 0.1));
            for (2..5) |u| {
                try fx.snakeParams(try std.fmt.bufPrint(&buf, "layers.{d}.layers.{d}.layers.0", .{ li, u }), cout);
                try fx.put(v, try std.fmt.bufPrint(&buf, "layers.{d}.layers.{d}.layers.1.weight", .{ li, u }), try fx.rand(&.{ cout, 7, cout }, f, 0.15));
                try fx.put(v, try std.fmt.bufPrint(&buf, "layers.{d}.layers.{d}.layers.1.bias", .{ li, u }), try fx.rand(&.{cout}, f, 0.1));
                try fx.snakeParams(try std.fmt.bufPrint(&buf, "layers.{d}.layers.{d}.layers.2", .{ li, u }), cout);
                try fx.put(v, try std.fmt.bufPrint(&buf, "layers.{d}.layers.{d}.layers.3.weight", .{ li, u }), try fx.rand(&.{ cout, 1, cout }, f, 0.3));
                try fx.put(v, try std.fmt.bufPrint(&buf, "layers.{d}.layers.{d}.layers.3.bias", .{ li, u }), try fx.rand(&.{cout}, f, 0.1));
            }
        }
        try fx.snakeParams("layers.3", 8);
        try fx.put(v, "layers.4.weight", try fx.rand(&.{ 2, 7, 8 }, f, 0.15));
        try fx.put(v, "layers.4.bias", try fx.rand(&.{2}, f, 0.1));
    }

    fn snakeParams(fx: *Fixture, prefix: []const u8, ch: c_int) !void {
        var buf: [160]u8 = undefined;
        try fx.put(&fx.e.vw, try std.fmt.bufPrint(&buf, "{s}.alpha", .{prefix}), try fx.rand(&.{ch}, .bfloat16, 0.3));
        try fx.put(&fx.e.vw, try std.fmt.bufPrint(&buf, "{s}.beta", .{prefix}), try fx.rand(&.{ch}, .bfloat16, 0.3));
    }
};

test "yue2 Graph port: AR, NAR and VAE forwards are bit-identical to the Scope code" {
    const a = testing.allocator;
    var fx = try Fixture.init(a);
    defer fx.deinit();
    const e = fx.e;
    var g = Graph.init(a, e.s);
    defer g.deinit();
    var sc = Scope.init(a, e.s);
    defer sc.deinit();

    const prefix = [_]u32{ EOD, 11, 12, 13, ABC_START, ABC_END, MUSIC_START };
    var kv = try Kv.init(&g, e.cfg, prefix.len + 4);
    defer kv.deinit();
    var okv = try legacy.ScopeKv.init(a, &sc, e.cfg, prefix.len + 4);
    defer okv.deinit(a);
    try expectBitEqual(try e.arForward(&g, &prefix, &kv), try sc.keep(try legacy.arForward(e, a, &prefix, &okv)));
    const next = [_]u32{CODEC_OFFSET + 5};
    try expectBitEqual(try e.arForward(&g, &next, &kv), try sc.keep(try legacy.arForward(e, a, &next, &okv)));
    for (kv.ks, okv.ks, kv.vs, okv.vs) |k, ko, v, vo| {
        try expectBitEqual(k, ko);
        try expectBitEqual(v, vo);
    }

    const negative = [_]u32{ EOD, 21, MUSIC_START };
    const smp = Sampling{ .temperature = 1, .top_p = 0.9, .top_k = 5, .min_tokens = 0, .max_tokens = 3 };
    const got = try e.generateTokens(a, &prefix, &negative, 1.5, smp, .semantic, 9, 1, null);
    defer a.free(got.ids);
    const want = try legacy.generateTokens(e, a, &prefix, &negative, 1.5, smp, .semantic, 9, 1);
    defer a.free(want.ids);
    try testing.expectEqualSlices(u32, want.ids, got.ids);
    try testing.expectEqual(want.truncated, got.truncated);

    const codec = [_]u32{ 3, 1, 4, 1, 5 };
    var ar_ids: [prefix.len + codec.len + 1]u32 = undefined;
    @memcpy(ar_ids[0..prefix.len], &prefix);
    for (codec, ar_ids[prefix.len..][0..codec.len]) |c, *o| o.* = c + CODEC_OFFSET;
    ar_ids[ar_ids.len - 1] = MUSIC_END;
    var ar_kv: [2]ArKv = undefined;
    var oar_kv: [2]ArKv = undefined;
    try testing.expectEqual(@as(usize, 2), try e.arPrefillKv(&g, &ar_ids, &ar_kv));
    const built = try legacy.arPrefillKv(e, a, &ar_ids, &oar_kv);
    defer for (oar_kv[0..built]) |x| {
        _ = mlx.mlx_array_free(x.k);
        _ = mlx.mlx_array_free(x.v);
    };
    for (ar_kv, oar_kv) |x, y| {
        try expectBitEqual(x.k, y.k);
        try expectBitEqual(x.v, y.v);
    }
    const state = try g.astype(try fx.rand(&.{ codec.len, LATENT_DIM }, .float32, 1), .bfloat16);
    try expectBitEqual(try e.velocity(&g, state, 1.0986123, &ar_kv, ar_ids.len), try sc.keep(try legacy.velocity(e, a, state, 1.0986123, &oar_kv, ar_ids.len)));
    try expectBitEqual(try e.synthesize(&g, &prefix, &codec, 7, 2, null), try sc.keep(try legacy.synthesize(e, a, &prefix, &codec, 7, 2)));

    // 10 frames in cores of 4 with a halo of 2: three tiles, both edges cropped.
    const z = try fx.rand(&.{ 10, LATENT_DIM }, .float32, 1);
    const pcm = try e.decodeLatents(a, z, 4, null);
    defer a.free(pcm);
    const old_pcm = try legacy.decodeLatents(e, a, z, 4);
    defer a.free(old_pcm);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(old_pcm), std.mem.sliceAsBytes(pcm));
    for (pcm) |x| try testing.expect(std.math.isFinite(x));
}

/// Real YuE2-3B layer geometry on GPU (2 layers for fast hermetic parity & µbench, < 0.5 s).
const GpuRealFixture = struct {
    e: *Engine,
    src: Graph,
    rng: u64 = 101,

    const VAE_JSON =
        \\{"decoder_config":{"strides":[2,2,4,4,5,6],"latent_dim":64},"decode_core_frames":32,"decode_halo_frames":4}
    ;

    fn init(a: std.mem.Allocator, layers: u32, with_w8a8: bool, with_fast: bool) !GpuRealFixture {
        const s = mlx.mlx_default_gpu_stream_new();
        const e = try a.create(Engine);
        e.* = .{
            .allocator = a,
            .s = s,
            .cfg = .{ .hidden = 2048, .layers = layers, .heads = 16, .kv_heads = 8, .hd = 128, .ffn = 6144, .eps = 1e-6, .rope_theta = 1e6, .max_latent_frames = 2048 },
            .gen = .{},
            .vae_parsed = try std.json.parseFromSlice(VaeFile, a, VAE_JSON, .{ .ignore_unknown_fields = true }),
            .w = Weights.init(a),
            .vw = Weights.init(a),
            .tok = undefined,
            .layers = try a.alloc(Layer, layers),
            .embed = .{},
            .norm = .{},
            .lm_head = undefined,
            .llm2vae = undefined,
            .vae2llm = undefined,
            .time_fc1 = undefined,
            .time_fc2 = undefined,
            .pos_embed = .{},
        };
        var fx = GpuRealFixture{ .e = e, .src = .init(a, s) };
        try fx.fill();
        if (with_w8a8 and w8a8.w8a8State().enabled and w8a8.nax()) {
            const converted = try e.w.w8.convert(a, &e.w.map, .{ .base = "model.layers.0.nar_self_attn.q_proj", .in_features = 2048 }, s);
            e.has_w8a8 = converted > 0;
        }
        try e.resolve();
        if (with_fast) try e.prepareFast();
        return fx;
    }

    fn deinit(fx: *GpuRealFixture) void {
        const e = fx.e;
        e.deinitFast();
        e.allocator.free(e.layers);
        e.w.deinit();
        e.vw.deinit();
        e.vae_parsed.deinit();
        fx.src.deinit();
        _ = mlx.mlx_stream_free(e.s);
        e.allocator.destroy(e);
    }

    fn rand(fx: *GpuRealFixture, sh: []const c_int, dt: mlx.mlx_dtype, scale_: f32) !A {
        fx.rng += 1;
        const key = try fx.src.call(mlx.mlx_random_key, .{fx.rng});
        const x = try fx.src.astype(try fx.src.call(mlx.mlx_random_normal, .{ sh.ptr, sh.len, mlx.mlx_dtype.float32, 0, scale_, key }), dt);
        try ops.eval(x);
        return x;
    }

    fn put(fx: *GpuRealFixture, w: *Weights, key: []const u8, x: A) !void {
        try w.map.put(try fx.e.allocator.dupe(u8, key), fx.src.escape(x));
    }

    fn proj8(fx: *GpuRealFixture, w: *Weights, name: []const u8, out: c_int, in: c_int) !void {
        var buf: [160]u8 = undefined;
        const dense = try fx.rand(&.{ out, in }, .bfloat16, 0.03);
        var qv = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(qv);
        try mlx.check(mlx.mlx_quantize(&qv, dense, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(8), "affine", .{}, fx.e.s));
        inline for (.{ "weight", "scales", "biases" }, 0..) |part, i| {
            var x = mlx.mlx_array_new();
            _ = mlx.mlx_vector_array_get(&x, qv, i);
            const owned = try fx.src.adopt(x);
            try ops.eval(owned);
            try fx.put(w, try std.fmt.bufPrint(&buf, "{s}." ++ part, .{name}), owned);
        }
    }

    fn fill(fx: *GpuRealFixture) !void {
        const c = fx.e.cfg;
        const w = &fx.e.w;
        const bf = mlx.mlx_dtype.bfloat16;
        var buf: [160]u8 = undefined;
        const paths = .{
            .{ "input_layernorm", "self_attn", "post_attention_layernorm", "mlp" },
            .{ "nar_input_layernorm", "nar_self_attn", "nar_pre_mlp_layernorm", "nar_mlp" },
        };
        for (0..c.layers) |li| inline for (paths) |p| {
            try fx.put(w, try std.fmt.bufPrint(&buf, "model.layers.{d}." ++ p[0] ++ ".weight", .{li}), try fx.rand(&.{c.hidden}, bf, 1));
            try fx.put(w, try std.fmt.bufPrint(&buf, "model.layers.{d}." ++ p[2] ++ ".weight", .{li}), try fx.rand(&.{c.hidden}, bf, 1));
            const at = "model.layers.{d}." ++ p[1];
            try fx.proj8(w, try std.fmt.bufPrint(&buf, at ++ ".q_proj", .{li}), c.heads * c.hd, c.hidden);
            try fx.proj8(w, try std.fmt.bufPrint(&buf, at ++ ".k_proj", .{li}), c.kv_heads * c.hd, c.hidden);
            try fx.proj8(w, try std.fmt.bufPrint(&buf, at ++ ".v_proj", .{li}), c.kv_heads * c.hd, c.hidden);
            try fx.proj8(w, try std.fmt.bufPrint(&buf, at ++ ".o_proj", .{li}), c.hidden, c.heads * c.hd);
            try fx.put(w, try std.fmt.bufPrint(&buf, at ++ ".q_norm.weight", .{li}), try fx.rand(&.{c.hd}, bf, 1));
            try fx.put(w, try std.fmt.bufPrint(&buf, at ++ ".k_norm.weight", .{li}), try fx.rand(&.{c.hd}, bf, 1));
            const mp = "model.layers.{d}." ++ p[3];
            const ffn: c_int = @intCast(c.ffn);
            try fx.proj8(w, try std.fmt.bufPrint(&buf, mp ++ ".gate_proj", .{li}), ffn, c.hidden);
            try fx.proj8(w, try std.fmt.bufPrint(&buf, mp ++ ".up_proj", .{li}), ffn, c.hidden);
            try fx.proj8(w, try std.fmt.bufPrint(&buf, mp ++ ".down_proj", .{li}), c.hidden, ffn);
        };
        try fx.put(w, "model.embed_tokens.weight", try fx.rand(&.{ @intCast(VOCAB), c.hidden }, bf, 0.5));
        try fx.put(w, "model.norm.weight", try fx.rand(&.{c.hidden}, bf, 1));
        try fx.proj8(w, "lm_head", @intCast(VOCAB), c.hidden);
        try fx.put(w, "llm2vae.weight", try fx.rand(&.{ LATENT_DIM, c.hidden }, bf, 0.03));
        try fx.put(w, "llm2vae.bias", try fx.rand(&.{LATENT_DIM}, bf, 0.05));
        try fx.put(w, "vae2llm.weight", try fx.rand(&.{ c.hidden, LATENT_DIM }, bf, 0.03));
        try fx.put(w, "time_embedder.fc1.weight", try fx.rand(&.{ c.hidden, TIME_FREQ }, bf, 0.03));
        try fx.put(w, "time_embedder.fc2.weight", try fx.rand(&.{ c.hidden, c.hidden }, bf, 0.03));
        try fx.put(w, "latent_pos_embed.pe", try fx.rand(&.{ c.max_latent_frames, c.hidden }, bf, 0.2));

        // 6-stage Oobleck VAE with YuE2's exact strides [2,2,4,4,5,6] (reversed: 6,5,4,4,2,2).
        const v = &fx.e.vw;
        const f = mlx.mlx_dtype.float32;
        const ch = [_]c_int{ 64, 32, 32, 16, 16, 8, 8 };
        const strides_rev = [_]c_int{ 6, 5, 4, 4, 2, 2 };
        try fx.put(v, "layers.0.weight", try fx.rand(&.{ ch[0], 7, LATENT_DIM }, f, 0.05));
        try fx.put(v, "layers.0.bias", try fx.rand(&.{ch[0]}, f, 0.05));
        for (strides_rev, 1..) |s_v, li| {
            const cin = ch[li - 1];
            const cout = ch[li];
            try fx.snakeParams(try std.fmt.bufPrint(&buf, "layers.{d}.layers.0", .{li}), cin);
            try fx.put(v, try std.fmt.bufPrint(&buf, "layers.{d}.layers.1.weight", .{li}), try fx.rand(&.{ cout, 2 * s_v, cin }, f, 0.08));
            try fx.put(v, try std.fmt.bufPrint(&buf, "layers.{d}.layers.1.bias", .{li}), try fx.rand(&.{cout}, f, 0.05));
            for (2..5) |u| {
                try fx.snakeParams(try std.fmt.bufPrint(&buf, "layers.{d}.layers.{d}.layers.0", .{ li, u }), cout);
                try fx.put(v, try std.fmt.bufPrint(&buf, "layers.{d}.layers.{d}.layers.1.weight", .{ li, u }), try fx.rand(&.{ cout, 7, cout }, f, 0.08));
                try fx.put(v, try std.fmt.bufPrint(&buf, "layers.{d}.layers.{d}.layers.1.bias", .{ li, u }), try fx.rand(&.{cout}, f, 0.05));
                try fx.snakeParams(try std.fmt.bufPrint(&buf, "layers.{d}.layers.{d}.layers.2", .{ li, u }), cout);
                try fx.put(v, try std.fmt.bufPrint(&buf, "layers.{d}.layers.{d}.layers.3.weight", .{ li, u }), try fx.rand(&.{ cout, 1, cout }, f, 0.1));
                try fx.put(v, try std.fmt.bufPrint(&buf, "layers.{d}.layers.{d}.layers.3.bias", .{ li, u }), try fx.rand(&.{cout}, f, 0.05));
            }
        }
        try fx.snakeParams("layers.7", ch[6]);
        try fx.put(v, "layers.8.weight", try fx.rand(&.{ 2, 7, ch[6] }, f, 0.1));
        try fx.put(v, "layers.8.bias", try fx.rand(&.{2}, f, 0.05));
    }

    fn snakeParams(fx: *GpuRealFixture, prefix: []const u8, ch: c_int) !void {
        var buf: [160]u8 = undefined;
        try fx.put(&fx.e.vw, try std.fmt.bufPrint(&buf, "{s}.alpha", .{prefix}), try fx.rand(&.{ch}, .float32, 0.25));
        try fx.put(&fx.e.vw, try std.fmt.bufPrint(&buf, "{s}.beta", .{prefix}), try fx.rand(&.{ch}, .float32, 0.25));
    }
};

fn cosineF32(a: std.mem.Allocator, x: A, y: A, s: S) !struct { cos: f64, rms: f64 } {
    var g = Graph.init(a, s);
    defer g.deinit();
    const xf = try g.contiguous(try g.astype(x, .float32));
    const yf = try g.contiguous(try g.astype(y, .float32));
    try ops.eval(xf);
    try ops.eval(yf);
    const n = mlx.mlx_array_size(xf);
    try testing.expectEqual(n, mlx.mlx_array_size(yf));
    const dx = mlx.mlx_array_data_float32(xf) orelse return error.NoData;
    const dy = mlx.mlx_array_data_float32(yf) orelse return error.NoData;
    var dot: f64 = 0;
    var nx: f64 = 0;
    var ny: f64 = 0;
    for (0..n) |i| {
        try testing.expect(std.math.isFinite(dx[i]) and std.math.isFinite(dy[i]));
        dot += @as(f64, dx[i]) * dy[i];
        nx += @as(f64, dx[i]) * dx[i];
        ny += @as(f64, dy[i]) * dy[i];
    }
    return .{ .cos = dot / (@sqrt(nx) * @sqrt(ny)), .rms = @sqrt(nx / ny) };
}

test "yue2 GPU parity: AR fused, batched CFG, KV reuse and GPU sampler match reference" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    var ref_fx = try GpuRealFixture.init(a, 2, false, false);
    defer ref_fx.deinit();
    var fast_fx = try GpuRealFixture.init(a, 2, false, true);
    defer fast_fx.deinit();

    var g = Graph.init(a, fast_fx.e.s);
    defer g.deinit();
    var sc = Scope.init(a, ref_fx.e.s);
    defer sc.deinit();

    // 1. AR prefill + decode + batched CFG (B=2, distinct offsets) vs legacy serial AR.
    const prefix = [_]u32{ EOD, 11, 12, 13, 14, 15, ABC_START, ABC_END, MUSIC_START };
    const neg = [_]u32{ EOD, 21, 22, MUSIC_START };
    var kv0 = try Kv.init(&g, fast_fx.e.cfg, 64);
    defer kv0.deinit();
    var kv1 = try Kv.init(&g, fast_fx.e.cfg, 64);
    defer kv1.deinit();
    var okv0 = try legacy.ScopeKv.init(a, &sc, ref_fx.e.cfg, 64);
    defer okv0.deinit(a);
    var okv1 = try legacy.ScopeKv.init(a, &sc, ref_fx.e.cfg, 64);
    defer okv1.deinit(a);

    const p0_got = try fast_fx.e.arForward(&g, &prefix, &kv0);
    const p0_ref = try sc.keep(try legacy.arForward(ref_fx.e, a, &prefix, &okv0));
    const m0 = try cosineF32(a, p0_got, p0_ref, fast_fx.e.s);
    try testing.expect(m0.cos > 0.9995 and m0.rms > 0.99 and m0.rms < 1.01);

    _ = try fast_fx.e.arForward(&g, &neg, &kv1);
    _ = try sc.keep(try legacy.arForward(ref_fx.e, a, &neg, &okv1));

    const step_id: u32 = CODEC_OFFSET + 42;
    const tok_arr = try g.fromSlice(i32, &.{@intCast(step_id)}, &.{1});
    const ph = fast_fx.e.phaseHead(.semantic);
    const cfg_got = try fast_fx.e.arForwardBatchedCfg(&g, tok_arr, .{ &kv0, &kv1 }, 1.5, ph.head);
    const c_ref = try sc.keep(try legacy.arForward(ref_fx.e, a, &.{step_id}, &okv0));
    const u_ref = try sc.keep(try legacy.arForward(ref_fx.e, a, &.{step_id}, &okv1));
    const cfg_ref_full = try sc.add(u_ref, try sc.mulLike(try sc.sub(c_ref, u_ref), 1.5));
    const cfg_ref = try g.sliceAxis(cfg_ref_full, 0, @intCast(MUSIC_END), @intCast(CODEC_OFFSET + CODEC_SIZE));
    const mc = try cosineF32(a, cfg_got, cfg_ref, fast_fx.e.s);
    try testing.expect(mc.cos > 0.999 and mc.rms > 0.99 and mc.rms < 1.01);

    // 2. GPU sampler vs host Sampler.pick token-for-token parity (semantic phase, with rep penalty).
    const smp = Sampling{ .temperature = 0.9, .top_p = 0.92, .top_k = 40, .repetition_penalty = 1.2, .penalty_window = 16, .min_tokens = 2, .max_tokens = 8 };
    var cpu_sampler = Sampler.init(a, 777);
    defer cpu_sampler.deinit();
    var gpu_prng = std.Random.DefaultPrng.init(777);
    var hist_gpu = try g.full(&.{16}, try g.adopt(mlx.mlx_array_new_int(ph.v_len)), .int32);
    var cpu_hist: std.ArrayList(u32) = .empty;
    defer cpu_hist.deinit(a);
    const host_full = try a.alloc(f32, VOCAB);
    defer a.free(host_full);
    for (0..6) |st| {
        const key = try g.call(mlx.mlx_random_key, .{@as(u64, 900 + st)});
        const lg = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ph.v_len}, 1, .float32, 0, 2.0, key });
        try ops.eval(lg);
        @memset(host_full, -1e9);
        @memcpy(host_full[MUSIC_END .. CODEC_OFFSET + CODEC_SIZE], (mlx.mlx_array_data_float32(lg) orelse return error.NoData)[0..@intCast(ph.v_len)]);
        const cpu_tok = try cpu_sampler.pick(host_full, smp, cpu_hist.items, @intCast(st), .semantic, 1);
        const drawn = try fast_fx.e.gpuSample(&g, lg, ph, .semantic, smp, hist_gpu, @intCast(st), &gpu_prng, 1);
        g.drop(hist_gpu);
        hist_gpu = drawn.next_hist;
        const gpu_tok = try Engine.readToken(drawn.global_tok);
        try testing.expectEqual(cpu_tok, gpu_tok);
        try cpu_hist.append(a, cpu_tok);
    }

    // 3. KV reuse (append MUSIC_END) vs fresh arPrefillKv.
    try fast_fx.e.arAppendNoHead(&g, &.{MUSIC_END}, &kv0);
    var full_ids: [prefix.len + 2]u32 = undefined;
    @memcpy(full_ids[0..prefix.len], &prefix);
    full_ids[prefix.len] = step_id;
    full_ids[prefix.len + 1] = MUSIC_END;
    var fresh_kv: [2]ArKv = undefined;
    _ = try fast_fx.e.arPrefillKv(&g, &full_ids, &fresh_kv);
    for (0..2) |li| {
        const k_reused = try g.sliceAxis(kv0.ks[li], 2, 0, @intCast(full_ids.len));
        const v_reused = try g.sliceAxis(kv0.vs[li], 2, 0, @intCast(full_ids.len));
        const mk = try cosineF32(a, k_reused, fresh_kv[li].k, fast_fx.e.s);
        const mv = try cosineF32(a, v_reused, fresh_kv[li].v, fast_fx.e.s);
        try testing.expect(mk.cos > 0.9999 and mv.cos > 0.9999);
    }
}

test "yue2 GPU parity: NAR W8A8 + qkvRope + addNorm match bf16 reference" {
    if (!@import("../../mlx/device.zig").naxAvailable()) return error.SkipZigTest;
    const a = testing.allocator;
    const prev_w8 = w8a8.w8a8State().enabled;
    w8a8.w8a8State().enabled = true;
    defer w8a8.w8a8State().enabled = prev_w8;

    var ref_fx = try GpuRealFixture.init(a, 2, false, false);
    defer ref_fx.deinit();
    var fast_fx = try GpuRealFixture.init(a, 2, true, true);
    defer fast_fx.deinit();
    try testing.expect(fast_fx.e.has_w8a8);

    var g = Graph.init(a, fast_fx.e.s);
    defer g.deinit();
    var sc = Scope.init(a, ref_fx.e.s);
    defer sc.deinit();

    const ar_len: usize = 137;
    const frames: c_int = 96;
    const ar_ids = try a.alloc(u32, ar_len);
    defer a.free(ar_ids);
    for (ar_ids, 0..) |*id, i| id.* = @intCast(100 + (i % 500));

    var ar_kv_ref: [2]ArKv = undefined;
    const built_ref = try legacy.arPrefillKv(ref_fx.e, a, ar_ids, &ar_kv_ref);
    defer for (ar_kv_ref[0..built_ref]) |kv| {
        _ = mlx.mlx_array_free(kv.k);
        _ = mlx.mlx_array_free(kv.v);
    };
    const state = try g.astype(try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ frames, LATENT_DIM }, 2, .float32, 0, 1.0, try g.call(mlx.mlx_random_key, .{55}) }), .bfloat16);
    try ops.eval(state);

    const v_ref = try sc.keep(try legacy.velocity(ref_fx.e, a, state, 1.0986123, &ar_kv_ref, @intCast(ar_len)));
    const v_got = try fast_fx.e.velocityOpt(&g, state, 1.0986123, &ar_kv_ref, null, null, @intCast(ar_len), null, null);
    w8a8.dropMemo();
    const m = try cosineF32(a, v_got, v_ref, fast_fx.e.s);
    std.debug.print("[yue2-gpu-parity] NAR w8a8+sdpa: cos={d:.6} rms_ratio={d:.4}\n", .{ m.cos, m.rms });
    try testing.expect(m.cos > 0.995 and m.rms > 0.97 and m.rms < 1.03);
}

test "yue2 GPU parity: the CUDA MXFP8 NAR matches the packed one" {
    const a = testing.allocator;
    const prev = w8a8.w8a8State().cuda_fp8;
    defer w8a8.w8a8State().cuda_fp8 = prev;
    w8a8.w8a8State().cuda_fp8 = true;
    if (!mxfp8.enabled()) return error.SkipZigTest;
    var got_fx = try GpuRealFixture.init(a, 2, false, true);
    defer got_fx.deinit();
    try testing.expect(got_fx.e.layers[0].nar.qkv_mx8 != null and got_fx.e.layers[0].nar.down_mx8 != null);
    w8a8.w8a8State().cuda_fp8 = false;
    var ref_fx = try GpuRealFixture.init(a, 2, false, true);
    defer ref_fx.deinit();

    var g = Graph.init(a, got_fx.e.s);
    defer g.deinit();
    const ar_len: usize = 137;
    const ar_ids = try a.alloc(u32, ar_len);
    defer a.free(ar_ids);
    for (ar_ids, 0..) |*id, i| id.* = @intCast(100 + (i % 500));
    var ar_kv: [2]ArKv = undefined;
    const built = try legacy.arPrefillKv(ref_fx.e, a, ar_ids, &ar_kv);
    defer for (ar_kv[0..built]) |kv| {
        _ = mlx.mlx_array_free(kv.k);
        _ = mlx.mlx_array_free(kv.v);
    };
    const state = try g.astype(try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ 96, LATENT_DIM }, 2, .float32, 0, 1.0, try g.call(mlx.mlx_random_key, .{55}) }), .bfloat16);
    try ops.eval(state);
    const v_ref = try ref_fx.e.velocityOpt(&g, state, 1.0986123, &ar_kv, null, null, @intCast(ar_len), null, null);
    const v_got = try got_fx.e.velocityOpt(&g, state, 1.0986123, &ar_kv, null, null, @intCast(ar_len), null, null);
    const m = try cosineF32(a, v_got, v_ref, got_fx.e.s);
    std.debug.print("[yue2-gpu-parity] NAR mxfp8: cos={d:.6} rms_ratio={d:.4}\n", .{ m.cos, m.rms });
    // MXFP8 rounds both operands of every NAR linear (~4% rms each): looser than the int8 route's bar.
    try testing.expect(m.cos > 0.99 and m.rms > 0.97 and m.rms < 1.03);
}

/// The memory a loaded engine from the pack at `dir` holds; the int8 NAR copies are evaluated by the conversion.
fn loadResident(io: std.Io, a: std.mem.Allocator, dir: []const u8) !usize {
    var before: usize = 0;
    _ = mlx.mlx_get_active_memory(&before);
    const e = try Engine.load(io, a, dir);
    defer e.deinit();
    w8a8.dropMemo();
    var after: usize = 0;
    _ = mlx.mlx_get_active_memory(&after);
    return after -| before;
}

// The NAR's int8 copies replace the packed linears the bill names (`nar_self_attn.` / `nar_mlp.`): a prefix the
// bill misses, or an original kept beside its copy, moves the resident delta off the billed one. YUE2_TEST_MODEL.
test "yue2 NAR: the w8a8 load holds what its bill says" {
    if (!@import("../../mlx/device.zig").naxAvailable()) return error.SkipZigTest;
    const dir = std.mem.span(std.c.getenv("YUE2_TEST_MODEL") orelse return error.SkipZigTest);
    const io = std.Io.Threaded.global_single_threaded.io();
    const prev = w8a8.w8a8State().enabled;
    defer w8a8.w8a8State().enabled = prev;
    w8a8.w8a8State().enabled = false;
    const packed_bytes = try loadResident(io, testing.allocator, dir);
    w8a8.w8a8State().enabled = true;
    const int8_bytes = try loadResident(io, testing.allocator, dir);
    const billed = try w8a8.billedDelta(io, dir, &.{"model.safetensors"});
    try w8a8.expectBilled(packed_bytes, int8_bytes, billed);
    // The NAR is a small share of the pack, inside expectBilled's 5%-of-pack slack: hold it to a tenth of its own bill.
    const got = @as(i64, @intCast(int8_bytes)) - @as(i64, @intCast(packed_bytes));
    try testing.expect(billed != 0 and @abs(got - billed) * 10 < @abs(billed));
}

// The MXFP8 copies replace the packed NAR linears they come from (one e8m0 scale per 32 is less than an 8-bit g64
// pack's bf16 scale and bias per 64), so the load holds no more than the packed one. YUE2_TEST_MODEL.
test "yue2 NAR: the CUDA MXFP8 load holds no more than the packed one" {
    const prev = w8a8.w8a8State().cuda_fp8;
    defer w8a8.w8a8State().cuda_fp8 = prev;
    w8a8.w8a8State().cuda_fp8 = true;
    if (!mxfp8.enabled()) return error.SkipZigTest;
    const dir = std.mem.span(std.c.getenv("YUE2_TEST_MODEL") orelse return error.SkipZigTest);
    const io = std.Io.Threaded.global_single_threaded.io();
    const mx8_bytes = try loadResident(io, testing.allocator, dir);
    w8a8.w8a8State().cuda_fp8 = false;
    const packed_bytes = try loadResident(io, testing.allocator, dir);
    std.debug.print("[yue2] resident: mxfp8 {d} vs packed {d}\n", .{ mx8_bytes, packed_bytes });
    try testing.expect(mx8_bytes <= packed_bytes);
}

test "yue2 GPU parity: Oobleck fused Snake + snakeRes + odd/even convT1Overlap match unfused decoder" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    var ref_fx = try GpuRealFixture.init(a, 1, false, false);
    defer ref_fx.deinit();
    var fast_fx = try GpuRealFixture.init(a, 1, false, true);
    defer fast_fx.deinit();

    var g = Graph.init(a, fast_fx.e.s);
    defer g.deinit();
    const z = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ 16, LATENT_DIM }, 2, .float32, 0, 1.0, try g.call(mlx.mlx_random_key, .{88}) });
    try ops.eval(z);

    const pcm_ref = try legacy.decodeLatents(ref_fx.e, a, z, 16);
    defer a.free(pcm_ref);
    const pcm_got = try fast_fx.e.decodeLatents(a, z, 16, null);
    defer a.free(pcm_got);
    try testing.expectEqual(pcm_ref.len, pcm_got.len);
    var dot: f64 = 0;
    var na: f64 = 0;
    var nb: f64 = 0;
    for (pcm_ref, pcm_got) |r, p| {
        try testing.expect(std.math.isFinite(p));
        dot += @as(f64, r) * p;
        na += @as(f64, p) * p;
        nb += @as(f64, r) * r;
    }
    const cos = dot / (@sqrt(na) * @sqrt(nb));
    const rms = @sqrt(na / nb);
    std.debug.print("[yue2-gpu-parity] VAE fused+polyphase f16 (strides 2,2,4,4,5,6): cos={d:.6} rms_ratio={d:.4}\n", .{ cos, rms });
    try testing.expect(cos > 0.9995 and rms > 0.99 and rms < 1.01);
}

test "yue2 ubench: GPU AR, NAR and VAE microbenchmarks" {
    if (std.c.getenv("YUE2_UBENCH") == null) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const prev_w8 = w8a8.w8a8State().enabled;
    w8a8.w8a8State().enabled = true;
    defer w8a8.w8a8State().enabled = prev_w8;

    var ref_fx = try GpuRealFixture.init(a, 2, false, false);
    defer ref_fx.deinit();
    var fast_fx = try GpuRealFixture.init(a, 2, true, true);
    defer fast_fx.deinit();

    const s = fast_fx.e.s;
    var g = Graph.init(a, s);
    defer g.deinit();
    var sc = Scope.init(a, s);
    defer sc.deinit();

    // ── 1. AR decode (2 layers, scaled to 28L + lm_head) ──
    const pfx = [_]u32{ EOD, 11, 12, 13, 14, 15, ABC_START, ABC_END, MUSIC_START };
    const neg = [_]u32{ EOD, 21, 22, MUSIC_START };
    var rkv0 = try legacy.ScopeKv.init(a, &sc, ref_fx.e.cfg, 128);
    defer rkv0.deinit(a);
    var rkv1 = try legacy.ScopeKv.init(a, &sc, ref_fx.e.cfg, 128);
    defer rkv1.deinit(a);
    var fkv0 = try Kv.initOn(a, s, fast_fx.e.cfg, 512);
    defer fkv0.deinit();
    var fkv1 = try Kv.initOn(a, s, fast_fx.e.cfg, 512);
    defer fkv1.deinit();
    try ops.eval(try sc.keep(try legacy.arForward(ref_fx.e, a, &pfx, &rkv0)));
    try ops.eval(try sc.keep(try legacy.arForward(ref_fx.e, a, &neg, &rkv1)));
    try ops.eval(try fast_fx.e.arForward(&g, &pfx, &fkv0));
    try ops.eval(try fast_fx.e.arForward(&g, &neg, &fkv1));

    const tok_u: u32 = CODEC_OFFSET + 7;
    const tok_a = try g.fromSlice(i32, &.{@intCast(tok_u)}, &.{1});
    const ph = fast_fx.e.phaseHead(.semantic);
    const N_AR = 8;

    // Baseline serial solo decode (2L + full 184k lm_head)
    {
        try ops.eval(try sc.keep(try legacy.arForward(ref_fx.e, a, &.{tok_u}, &rkv0)));
        const t0 = std.Io.Timestamp.now(io, .awake).toNanoseconds();
        for (0..N_AR) |_| {
            const lg = try sc.keep(try legacy.arForward(ref_fx.e, a, &.{tok_u}, &rkv0));
            try ops.eval(lg);
        }
        const ms = @as(f64, @floatFromInt(std.Io.Timestamp.now(io, .awake).toNanoseconds() - t0)) / (1e6 * N_AR);
        std.debug.print("[yue2-ubench] AR solo 2L+full_lm_head (baseline): {d:.3} ms/step\n", .{ms});
    }
    // Fast solo decode (2L fused + sliced 32k lm_head)
    {
        const x0 = try g.reshape(try g.take(fast_fx.e.embed, tok_a, 0), &.{ 1, 1, 2048 });
        try ops.eval(try fast_fx.e.arTrunk(&g, x0, &fkv0, ph.head));
        const t0 = std.Io.Timestamp.now(io, .awake).toNanoseconds();
        for (0..N_AR) |_| {
            var sg = g.scope();
            defer sg.deinit();
            const xt = try sg.reshape(try sg.take(fast_fx.e.embed, tok_a, 0), &.{ 1, 1, 2048 });
            const lg = try fast_fx.e.arTrunk(&sg, xt, &fkv0, ph.head);
            try ops.eval(lg);
        }
        const ms = @as(f64, @floatFromInt(std.Io.Timestamp.now(io, .awake).toNanoseconds() - t0)) / (1e6 * N_AR);
        std.debug.print("[yue2-ubench] AR solo 2L+sliced_lm_head (fast):   {d:.3} ms/step\n", .{ms});
    }
    // Baseline serial CFG (2x 2L + 2x full 184k lm_head)
    {
        const t0 = std.Io.Timestamp.now(io, .awake).toNanoseconds();
        for (0..N_AR) |_| {
            const c = try sc.keep(try legacy.arForward(ref_fx.e, a, &.{tok_u}, &rkv0));
            const u = try sc.keep(try legacy.arForward(ref_fx.e, a, &.{tok_u}, &rkv1));
            try ops.eval(try sc.add(u, try sc.mulLike(try sc.sub(c, u), 1.5)));
        }
        const ms = @as(f64, @floatFromInt(std.Io.Timestamp.now(io, .awake).toNanoseconds() - t0)) / (1e6 * N_AR);
        std.debug.print("[yue2-ubench] AR CFG 2L serial (baseline):        {d:.3} ms/step\n", .{ms});
    }
    // Fast batched CFG (B=2, 1x 2L + 1x sliced 32k lm_head)
    {
        try ops.eval(try fast_fx.e.arForwardBatchedCfg(&g, tok_a, .{ &fkv0, &fkv1 }, 1.5, ph.head));
        const t0 = std.Io.Timestamp.now(io, .awake).toNanoseconds();
        for (0..N_AR) |_| {
            var sg = g.scope();
            defer sg.deinit();
            const lg = try fast_fx.e.arForwardBatchedCfg(&sg, tok_a, .{ &fkv0, &fkv1 }, 1.5, ph.head);
            try ops.eval(lg);
        }
        const ms = @as(f64, @floatFromInt(std.Io.Timestamp.now(io, .awake).toNanoseconds() - t0)) / (1e6 * N_AR);
        std.debug.print("[yue2-ubench] AR CFG 2L batched B=2 (fast):       {d:.3} ms/step\n", .{ms});
    }

    // ── 2. NAR velocity (2 layers, ar_len=1024, frames=512) ──
    const ar_len: c_int = 1024;
    const frames: c_int = 512;
    var nar_kv: [2]ArKv = undefined;
    for (0..2) |li| {
        nar_kv[li] = .{
            .k = try g.astype(try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ 1, 8, ar_len, 128 }, 4, .float32, 0, 1.0, try g.call(mlx.mlx_random_key, .{@as(u64, 300 + li * 2)}) }), .bfloat16),
            .v = try g.astype(try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ 1, 8, ar_len, 128 }, 4, .float32, 0, 1.0, try g.call(mlx.mlx_random_key, .{@as(u64, 301 + li * 2)}) }), .bfloat16),
        };
        try ops.eval(nar_kv[li].k);
        try ops.eval(nar_kv[li].v);
    }
    const state = try g.astype(try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ frames, LATENT_DIM }, 2, .float32, 0, 1.0, try g.call(mlx.mlx_random_key, .{350}) }), .bfloat16);
    try ops.eval(state);
    const pos_sl = try g.sliceAxis(fast_fx.e.pos_embed, 0, 0, frames + 2);
    const nar_off = try g.fromSlice(i32, &.{ar_len}, &.{1});
    const N_NAR = 5;

    {
        try ops.eval(try sc.keep(try legacy.velocity(ref_fx.e, a, state, 0.5, &nar_kv, ar_len)));
        const t0 = std.Io.Timestamp.now(io, .awake).toNanoseconds();
        for (0..N_NAR) |_| {
            const v = try sc.keep(try legacy.velocity(ref_fx.e, a, state, 0.5, &nar_kv, ar_len));
            try ops.eval(v);
        }
        const ms = @as(f64, @floatFromInt(std.Io.Timestamp.now(io, .awake).toNanoseconds() - t0)) / (1e6 * N_NAR);
        std.debug.print("[yue2-ubench] NAR 2L (ar=1024,T=512) baseline:    {d:.3} ms/NFE (28L ~{d:.1} ms)\n", .{ ms, ms * 14.0 });
    }
    {
        try ops.eval(try fast_fx.e.velocityOpt(&g, state, 0.5, &nar_kv, null, null, ar_len, pos_sl, nar_off));
        const t0 = std.Io.Timestamp.now(io, .awake).toNanoseconds();
        for (0..N_NAR) |_| {
            var sg = g.scope();
            defer sg.deinit();
            const v = try fast_fx.e.velocityOpt(&sg, state, 0.5, &nar_kv, null, null, ar_len, pos_sl, nar_off);
            try ops.eval(v);
        }
        const ms = @as(f64, @floatFromInt(std.Io.Timestamp.now(io, .awake).toNanoseconds() - t0)) / (1e6 * N_NAR);
        std.debug.print("[yue2-ubench] NAR 2L (ar=1024,T=512) fast({s}):   {d:.3} ms/NFE (28L ~{d:.1} ms)\n", .{ if (fast_fx.e.has_w8a8) "w8a8" else "qmm", ms, ms * 14.0 });
    }
    // Pre-allocated KV buffer (in-place tail sliceUpdate vs concat)
    {
        var kg = g.scope();
        defer kg.deinit();
        var bufs: [2]ArKv = undefined;
        const tail_z = try kg.zeros(&.{ 1, 8, frames + 2, 128 }, .bfloat16);
        for (0..2) |li| {
            bufs[li] = .{
                .k = try kg.concat(&.{ nar_kv[li].k, tail_z }, 2),
                .v = try kg.concat(&.{ nar_kv[li].v, tail_z }, 2),
            };
            try ops.eval(bufs[li].k);
            try ops.eval(bufs[li].v);
        }
        try ops.eval(try fast_fx.e.velocityOpt(&g, state, 0.5, null, &bufs, &kg, ar_len, pos_sl, nar_off));
        const t0 = std.Io.Timestamp.now(io, .awake).toNanoseconds();
        for (0..N_NAR) |_| {
            var sg = g.scope();
            defer sg.deinit();
            const v = try fast_fx.e.velocityOpt(&sg, state, 0.5, null, &bufs, &kg, ar_len, pos_sl, nar_off);
            try ops.eval(v);
        }
        const ms = @as(f64, @floatFromInt(std.Io.Timestamp.now(io, .awake).toNanoseconds() - t0)) / (1e6 * N_NAR);
        std.debug.print("[yue2-ubench] NAR 2L (ar=1024,T=512) preallocKV:  {d:.3} ms/NFE (28L ~{d:.1} ms)\n", .{ ms, ms * 14.0 });
    }
    w8a8.dropMemo();

    // ── 3. Oobleck VAE decode (64 frames, 6 stages [2,2,4,4,5,6]) ──
    const z_vae = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ 1, 64, LATENT_DIM }, 3, .float32, 0, 1.0, try g.call(mlx.mlx_random_key, .{399}) });
    try ops.eval(z_vae);
    const N_VAE = 4;
    {
        try ops.eval(try sc.keep(try legacy.decodeWindow(ref_fx.e, a, z_vae)));
        const t0 = std.Io.Timestamp.now(io, .awake).toNanoseconds();
        for (0..N_VAE) |_| {
            const o = try sc.keep(try legacy.decodeWindow(ref_fx.e, a, z_vae));
            try ops.eval(o);
        }
        const ms = @as(f64, @floatFromInt(std.Io.Timestamp.now(io, .awake).toNanoseconds() - t0)) / (1e6 * N_VAE);
        std.debug.print("[yue2-ubench] VAE 6-stage (64f) baseline:         {d:.3} ms/tile\n", .{ms});
    }
    {
        try ops.eval(try fast_fx.e.decodeWindow(&g, z_vae));
        const t0 = std.Io.Timestamp.now(io, .awake).toNanoseconds();
        for (0..N_VAE) |_| {
            var sg = g.scope();
            defer sg.deinit();
            const o = try fast_fx.e.decodeWindow(&sg, z_vae);
            try ops.eval(o);
        }
        const ms = @as(f64, @floatFromInt(std.Io.Timestamp.now(io, .awake).toNanoseconds() - t0)) / (1e6 * N_VAE);
        std.debug.print("[yue2-ubench] VAE 6-stage (64f) fused+polyphase:  {d:.3} ms/tile\n", .{ms});
    }
}

test "yue2 real bench: end-to-end 3B hot benchmark with per-stage breakdown" {
    if (std.c.getenv("YUE2_BENCH") == null) return error.SkipZigTest;
    const a = testing.allocator;
    const prev_log = log.sinks_shared.get().stderr_enabled;
    log.sinks_shared.get().stderr_enabled = true;
    defer log.sinks_shared.get().stderr_enabled = prev_log;
    const prev_w8 = w8a8.w8a8State().enabled;
    w8a8.w8a8State().enabled = std.c.getenv("YUE2_BENCH_NO_W8A8") == null;
    defer w8a8.w8a8State().enabled = prev_w8;

    const e = try testEngine();
    defer e.deinit();
    const lyrics =
        \\[Verse]
        \\Sunlight pouring through the window pane
        \\Dancing softly in the summer rain
        \\[Chorus]
        \\Hold onto the melody tonight
        \\Everything is gonna be alright
    ;
    // Warmup (short 5s song, 4 ODE steps) so Metal JIT compiles are excluded from timed runs.
    {
        const warm = try e.generate(a, .{ .style = "pop, bright, female vocal, piano", .lyrics = lyrics, .cot = .off, .max_frames = 125, .steps = 4, .seed = 1 }, null);
        a.free(warm.wav);
        if (warm.abc) |t| a.free(t);
    }

    // Timed run 1: cot=full (ABC planning + semantic + 32-step NAR + Oobleck VAE), up to 60s.
    {
        std.debug.print("\n=== REAL 3B BENCH: cot=full (w8a8={s}) ===\n", .{if (e.has_w8a8) "on" else "off"});
        const song = try e.generate(a, .{ .style = "pop, bright, female vocal, acoustic guitar, upbeat", .lyrics = lyrics, .cot = .full, .max_frames = 1500, .steps = 32, .seed = 42 }, null);
        std.debug.print("  WAV bytes: {d}, ABC bytes: {d}\n", .{ song.wav.len, if (song.abc) |t| t.len else 0 });
        try testing.expectEqualStrings("RIFF", song.wav[0..4]);
        a.free(song.wav);
        if (song.abc) |t| a.free(t);
    }
    // Timed run 2: cot=off (batched CFG B=2 + 32-step NAR + Oobleck VAE), up to 60s.
    {
        std.debug.print("\n=== REAL 3B BENCH: cot=off CFG (w8a8={s}) ===\n", .{if (e.has_w8a8) "on" else "off"});
        const song = try e.generate(a, .{ .style = "pop, bright, female vocal, acoustic guitar, upbeat", .lyrics = lyrics, .cot = .off, .max_frames = 1500, .steps = 32, .seed = 42 }, null);
        std.debug.print("  WAV bytes: {d}\n", .{song.wav.len});
        try testing.expectEqualStrings("RIFF", song.wav[0..4]);
        a.free(song.wav);
        if (song.abc) |t| a.free(t);
    }
}
