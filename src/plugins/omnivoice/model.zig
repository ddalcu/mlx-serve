//! OmniVoice on MLX, after k2-fsa/OmniVoice (Apache-2.0) `omnivoice/models/omnivoice.py`. A Qwen3 trunk reads
//! [style | text | reference codes | target] with NO causal mask (positions 0..L-1); an audio position embeds as the
//! sum of its codebooks' rows. Per-codebook heads score the target; 32 masked-diffusion steps unmask it by confidence
//! (classifier-free guidance against the target alone, a layer penalty, Gumbel position noise). The Higgs Audio v2
//! tokenizer's acoustic decoder (DAC, its `tanh` removed) turns the codes into 24 kHz audio.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const params = @import("../../sdk/quant/params.zig");
const embedding = @import("../../sdk/blocks/embedding.zig");
const snake = @import("../../sdk/blocks/vae/snake.zig").snake;
const load_mod = @import("../../sdk/weights/load.zig");
const tokenizer_mod = @import("../../sdk/tokenizer/tokenizer.zig");
const Progress = @import("../../sdk/media/progress.zig").Progress;
const wav = @import("../../sdk/media/wav.zig");
const log = @import("../../sdk/util/log.zig");
const config = @import("config.zig");
const text = @import("text.zig");
const audio = @import("audio.zig");

const Allocator = std.mem.Allocator;
const Array = ops.Array;
const Graph = ops.Graph;
const Weights = load_mod.Weights;

/// `OmniVoiceGenerationConfig` defaults.
pub const steps = 32;
const guidance: f32 = 2.0;
const t_shift: f32 = 0.1;
const layer_penalty: f32 = 5.0;
const position_temperature: f32 = 5.0;
/// Speech estimated past 30 s is generated in chunks of about 15 s, each after the first one as its reference.
const chunk_threshold = 30 * text.frame_rate;
const chunk_seconds = 15.0;

const specials = [_][]const u8{ "<|denoise|>", "<|lang_start|>", "<|lang_end|>", "<|instruct_start|>", "<|instruct_end|>", "<|text_start|>", "<|text_end|>" };

/// A linear or a table, dense or affine-quantized (its bits and group read from its own geometry).
const Proj = struct {
    w: Array,
    scales: Array = .{},
    biases: Array = .{},
    bits: u32 = 0,
    group: u32 = 0,

    fn forward(p: Proj, g: *Graph, x: Array) !Array {
        if (p.scales.ctx == null) return g.linear(x, p.w, null);
        return g.qmm(x, p.w, p.scales, p.biases, @intCast(p.group), @intCast(p.bits));
    }

    /// Rows `ids` in `dt`.
    fn rows(p: Proj, g: *Graph, ids: Array, dt: ops.Dtype) !Array {
        if (p.scales.ctx == null) return g.astype(try g.take(p.w, ids, 0), dt);
        return g.adopt(try embedding.gatherQuantizedRows(g.s, p.w, p.scales, p.biases, ids, p.group, p.bits, .affine, .{}, .{ .value = dt, .has_value = true }));
    }

    fn sliceRows(p: Proj, g: *Graph, lo: u32, hi: u32) !Proj {
        var r = p;
        r.w = try g.sliceAxis(p.w, 0, @intCast(lo), @intCast(hi));
        if (p.scales.ctx != null) {
            r.scales = try g.sliceAxis(p.scales, 0, @intCast(lo), @intCast(hi));
            r.biases = try g.sliceAxis(p.biases, 0, @intCast(lo), @intCast(hi));
        }
        return r;
    }
};

const Layer = struct {
    in_norm: Array,
    post_norm: Array,
    q_norm: Array,
    k_norm: Array,
    q: Proj,
    k: Proj,
    v: Proj,
    o: Proj,
    gate: Proj,
    up: Proj,
    down: Proj,
};

/// One DAC residual unit: snake, conv k7 (dilated), snake, conv k1, added to its input.
const Unit = struct { a1: Array, w1: Array, b1: Array, a2: Array, w2: Array, b2: Array };

const Block = struct { stride: u32, alpha: Array, w: Array, b: Array, units: [3]Unit };

/// The acoustic decoder, every weight f32 in MLX's channels-last layout. `tables[q]` folds codebook q's
/// `project_out` and the shared `fc2` into one [codebook_size, 256] lookup (`fc2_b` added once).
const Codec = struct {
    tables: [config.max_codebooks]Array = undefined,
    fc2_b: Array = .{},
    conv1_w: Array = .{},
    conv1_b: Array = .{},
    blocks: []Block = &.{},
    alpha: Array = .{},
    conv2_w: Array = .{},
    conv2_b: Array = .{},
};

const dilations = [3]c_int{ 1, 3, 9 };

pub const Request = struct {
    text: []const u8,
    /// A language id (`languages.all`), or null for none.
    language: ?[]const u8 = null,
    /// A resolved voice-design instruct (`text.resolveInstruct`), or null.
    instruct: ?[]const u8 = null,
    speed: f64 = 1.0,
    /// Seconds; overrides the estimate (and paces the chunks by it).
    duration: ?f64 = null,
    seed: u64 = 0,
};

/// The frames a request asks for and the pace its chunks keep (`_preprocess_all`).
pub fn plan(req: Request) struct { frames: u32, speed: f64 } {
    if (req.duration) |d| {
        const est = text.targetFrames(req.text, null, 1.0);
        const target = @max(1, @as(u32, @intFromFloat(d * text.frame_rate)));
        return .{ .frames = target, .speed = @as(f64, @floatFromInt(est)) / @as(f64, @floatFromInt(target)) };
    }
    return .{ .frames = text.targetFrames(req.text, null, req.speed), .speed = req.speed };
}

pub const Synth = struct {
    a: Allocator,
    s: ops.Stream,
    geo: config.Geometry,
    weights: Weights,
    /// Arrays derived at load (sliced tables, the codec's f32 weights); freed at unload.
    owned: Graph,
    tok: tokenizer_mod.Tokenizer,
    /// The trunk's activation dtype: its final norm's.
    dt: ops.Dtype = .bfloat16,
    embed: Proj = undefined,
    audio_embed: [config.max_codebooks]Proj = undefined,
    heads: [config.max_codebooks]Proj = undefined,
    layers: []Layer = &.{},
    norm: Array = .{},
    codec: Codec = .{},

    pub fn load(io: std.Io, a: Allocator, s: ops.Stream, dir: []const u8) !*Synth {
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const ar = arena.allocator();
        const cfg_text = try readFile(io, ar, dir, "config.json");
        const geo = config.parse(ar, cfg_text) catch |e| return fail("config.json", e);
        const rate = config.codecRate(ar, try readFile(io, ar, dir, "audio_tokenizer/config.json")) catch |e| return fail("audio_tokenizer/config.json", e);
        if (rate != audio.sample_rate) return fail("audio_tokenizer/config.json", error.UnsupportedSampleRate);

        const self = try a.create(Synth);
        errdefer a.destroy(self);
        self.* = .{ .a = a, .s = s, .geo = geo, .weights = undefined, .owned = .init(a, s), .tok = undefined };
        errdefer self.owned.deinit();
        self.weights = try load_mod.loadWeights(io, a, dir);
        errdefer self.weights.deinit();
        self.tok = try tokenizer_mod.loadTokenizerAny(io, a, dir);
        errdefer self.tok.deinit();
        for (specials) |sp| if (self.tok.specialTokenId(sp) == null) return fail(sp, error.MissingSpecialToken);
        try self.loadTrunk();
        errdefer a.free(self.layers);
        try self.loadCodec(dir);
        return self;
    }

    pub fn destroy(self: *Synth) void {
        self.a.free(self.codec.blocks);
        self.a.free(self.layers);
        self.owned.deinit();
        self.tok.deinit();
        self.weights.deinit();
        self.a.destroy(self);
    }

    fn loadTrunk(self: *Synth) !void {
        const w = &self.weights;
        const geo = self.geo;
        // mlx-community's layout (`backbone.`, a table and a head per codebook) or k2-fsa's (`llm.`, one of each).
        const pre: []const u8 = if (w.get("backbone.norm.weight") != null) "backbone." else if (w.get("llm.norm.weight") != null) "llm." else return fail("backbone.norm.weight", error.MissingWeight);
        self.norm = try vec(w, "{s}norm.weight", .{pre}, geo.hidden);
        self.dt = ops.dtype(self.norm);
        self.embed = try proj(w, "{s}embed_tokens", .{pre}, geo.vocab, geo.hidden);
        const qd = geo.heads * geo.head_dim;
        const kd = geo.kv_heads * geo.head_dim;
        self.layers = try self.a.alloc(Layer, geo.layers);
        errdefer self.a.free(self.layers);
        for (self.layers, 0..) |*l, i| l.* = .{
            .in_norm = try vec(w, "{s}layers.{d}.input_layernorm.weight", .{ pre, i }, geo.hidden),
            .post_norm = try vec(w, "{s}layers.{d}.post_attention_layernorm.weight", .{ pre, i }, geo.hidden),
            .q_norm = try vec(w, "{s}layers.{d}.self_attn.q_norm.weight", .{ pre, i }, geo.head_dim),
            .k_norm = try vec(w, "{s}layers.{d}.self_attn.k_norm.weight", .{ pre, i }, geo.head_dim),
            .q = try proj(w, "{s}layers.{d}.self_attn.q_proj", .{ pre, i }, qd, geo.hidden),
            .k = try proj(w, "{s}layers.{d}.self_attn.k_proj", .{ pre, i }, kd, geo.hidden),
            .v = try proj(w, "{s}layers.{d}.self_attn.v_proj", .{ pre, i }, kd, geo.hidden),
            .o = try proj(w, "{s}layers.{d}.self_attn.o_proj", .{ pre, i }, geo.hidden, qd),
            .gate = try proj(w, "{s}layers.{d}.mlp.gate_proj", .{ pre, i }, geo.inter, geo.hidden),
            .up = try proj(w, "{s}layers.{d}.mlp.up_proj", .{ pre, i }, geo.inter, geo.hidden),
            .down = try proj(w, "{s}layers.{d}.mlp.down_proj", .{ pre, i }, geo.hidden, geo.inter),
        };
        const n = geo.codebooks;
        const v = geo.audio_vocab;
        if (w.get("audio_embeddings.0.weight") != null) {
            for (0..n) |q| {
                self.audio_embed[q] = try proj(w, "audio_embeddings.{d}", .{q}, v, geo.hidden);
                self.heads[q] = try proj(w, "audio_heads.{d}", .{q}, v, geo.hidden);
            }
        } else {
            // Codebook q's rows sit at q * audio_vocab (`codebook_layer_offsets`).
            const all_e = try proj(w, "audio_embeddings", .{}, n * v, geo.hidden);
            const all_h = try proj(w, "audio_heads", .{}, n * v, geo.hidden);
            for (0..n) |q| {
                const lo: u32 = @intCast(q * v);
                self.audio_embed[q] = try all_e.sliceRows(&self.owned, lo, lo + v);
                self.heads[q] = try all_h.sliceRows(&self.owned, lo, lo + v);
            }
        }
        var all: std.ArrayList(Array) = .empty;
        defer all.deinit(self.a);
        var it = w.map.valueIterator();
        while (it.next()) |x| try all.append(self.a, x.*);
        for (self.audio_embed[0..n], self.heads[0..n]) |e, h| try all.appendSlice(self.a, &.{ e.w, h.w });
        try ops.evalMany(all.items);
    }

    fn loadCodec(self: *Synth, dir: []const u8) !void {
        var cw = try load_mod.loadWeightsFile(self.a, dir, "audio_tokenizer/model.safetensors");
        defer cw.deinit();
        const w = &cw;
        var g = self.owned.scope();
        defer g.deinit();
        var kept: std.ArrayList(Array) = .empty;
        defer kept.deinit(self.a);
        const keep = struct {
            fn f(s: *Synth, l: *std.ArrayList(Array), x: Array) !Array {
                const k = try s.owned.keep(x);
                try l.append(s.a, k);
                return k;
            }
        }.f;

        const fc2_w = try f32Of(&g, try arr(w, "fc2.weight", .{}));
        const fc2_b = try f32Of(&g, try arr(w, "fc2.bias", .{}));
        const sh = ops.shape(fc2_w);
        if (sh.len != 2 or ops.shape(fc2_b).len != 1 or ops.shape(fc2_b)[0] != sh[0]) return fail("fc2.weight", error.BadShape);
        const latent = sh[0];
        const width = sh[1];
        for (0..self.geo.codebooks) |q| {
            const e = try f32Of(&g, try arr(w, "quantizer.quantizers.{d}.codebook.embed", .{q}));
            const po_w = try f32Of(&g, try arr(w, "quantizer.quantizers.{d}.project_out.weight", .{q}));
            const po_b = try f32Of(&g, try arr(w, "quantizer.quantizers.{d}.project_out.bias", .{q}));
            const es = ops.shape(e);
            const ps = ops.shape(po_w);
            // Every code but the mask has a row.
            if (es.len != 2 or !is(es[0], self.geo.audio_vocab - 1) or ps.len != 2 or ps[0] != width or ps[1] != es[1]) return fail("quantizer.quantizers.N.codebook.embed", error.BadShape);
            self.codec.tables[q] = try keep(self, &kept, try g.linear(try g.linear(e, po_w, po_b), fc2_w, null));
        }
        self.codec.fc2_b = try keep(self, &kept, fc2_b);
        self.codec.conv1_w = try keep(self, &kept, try convOf(&g, w, "acoustic_decoder.conv1", .{}, null, latent, 7));
        var ch = ops.shape(self.codec.conv1_w)[0];
        self.codec.conv1_b = try keep(self, &kept, try biasOf(&g, w, "acoustic_decoder.conv1", .{}, ch));

        var blocks: std.ArrayList(Block) = .empty;
        errdefer blocks.deinit(self.a);
        var hop: u32 = 1;
        var nb: [256]u8 = undefined;
        var i: usize = 0;
        while (w.get(try nameOf(&nb, "acoustic_decoder.block.{d}.conv_t1.weight", .{i}))) |t| : (i += 1) {
            const ts = ops.shape(t);
            if (ts.len != 3 or ts[0] != ch or @rem(ts[2], 2) != 0 or ts[2] < 2) return fail("acoustic_decoder.block.N.conv_t1.weight", error.BadShape);
            const out = ts[1];
            var b: Block = .{
                .stride = @intCast(@divExact(ts[2], 2)),
                .alpha = try keep(self, &kept, try alphaOf(&g, w, "acoustic_decoder.block.{d}.snake1.alpha", .{i}, ch)),
                // ConvTranspose1d's [in, out, k] as MLX's [out, k, in].
                .w = try keep(self, &kept, try g.transpose(try f32Of(&g, t), &.{ 1, 2, 0 })),
                .b = try keep(self, &kept, try biasOf(&g, w, "acoustic_decoder.block.{d}.conv_t1", .{i}, out)),
                .units = undefined,
            };
            for (&b.units, 1..) |*u, ui| u.* = .{
                .a1 = try keep(self, &kept, try alphaOf(&g, w, "acoustic_decoder.block.{d}.res_unit{d}.snake1.alpha", .{ i, ui }, out)),
                .w1 = try keep(self, &kept, try convOf(&g, w, "acoustic_decoder.block.{d}.res_unit{d}.conv1", .{ i, ui }, out, out, 7)),
                .b1 = try keep(self, &kept, try biasOf(&g, w, "acoustic_decoder.block.{d}.res_unit{d}.conv1", .{ i, ui }, out)),
                .a2 = try keep(self, &kept, try alphaOf(&g, w, "acoustic_decoder.block.{d}.res_unit{d}.snake2.alpha", .{ i, ui }, out)),
                .w2 = try keep(self, &kept, try convOf(&g, w, "acoustic_decoder.block.{d}.res_unit{d}.conv2", .{ i, ui }, out, out, 1)),
                .b2 = try keep(self, &kept, try biasOf(&g, w, "acoustic_decoder.block.{d}.res_unit{d}.conv2", .{ i, ui }, out)),
            };
            try blocks.append(self.a, b);
            hop *= b.stride;
            ch = out;
        }
        if (blocks.items.len == 0 or hop * text.frame_rate != audio.sample_rate) return fail("acoustic_decoder.block.N.conv_t1.weight", error.UnsupportedHop);
        self.codec.alpha = try keep(self, &kept, try alphaOf(&g, w, "acoustic_decoder.snake1.alpha", .{}, ch));
        self.codec.conv2_w = try keep(self, &kept, try convOf(&g, w, "acoustic_decoder.conv2", .{}, 1, ch, 7));
        self.codec.conv2_b = try keep(self, &kept, try biasOf(&g, w, "acoustic_decoder.conv2", .{}, 1));
        try ops.evalMany(kept.items);
        self.codec.blocks = try blocks.toOwnedSlice(self.a);
    }

    // ── text ──

    fn appendEncoded(self: *const Synth, a: Allocator, ids: *std.ArrayList(u32), s: []const u8) !void {
        const got = try self.tok.encode(a, s);
        defer a.free(got);
        for (got) |id| if (id >= self.geo.vocab) return error.TokenOutOfRange;
        try ids.appendSlice(a, got);
    }

    /// `_prepare_inference_inputs`' text half: the style tokens, then the wrapped text with each non-verbal tag
    /// tokenized on its own.
    fn promptIds(self: *const Synth, a: Allocator, body: []const u8, ref_text: ?[]const u8, req: Request) ![]u32 {
        var ids: std.ArrayList(u32) = .empty;
        errdefer ids.deinit(a);
        const style = try std.fmt.allocPrint(a, "{s}<|lang_start|>{s}<|lang_end|><|instruct_start|>{s}<|instruct_end|>", .{
            if (ref_text != null) "<|denoise|>" else "", req.language orelse "None", req.instruct orelse "None",
        });
        defer a.free(style);
        try self.appendEncoded(a, &ids, style);
        const combined = try text.combine(a, body, ref_text);
        defer a.free(combined);
        const wrapped = try std.fmt.allocPrint(a, "<|text_start|>{s}<|text_end|>", .{combined});
        defer a.free(wrapped);
        var at: usize = 0;
        while (text.nextTag(wrapped, at)) |r| {
            if (r[0] > at) try self.appendEncoded(a, &ids, wrapped[at..r[0]]);
            try self.appendEncoded(a, &ids, wrapped[r[0]..r[1]]);
            at = r[1];
        }
        if (at < wrapped.len) try self.appendEncoded(a, &ids, wrapped[at..]);
        return ids.toOwnedSlice(a);
    }

    // ── trunk ──

    /// The summed codebook rows of `codes` (codebook-major, `n` frames each): [n, hidden] in the trunk's dtype.
    fn audioRows(self: *const Synth, parent: *Graph, codes: []const u32, n: usize) !Array {
        var g = parent.scope();
        defer g.deinit();
        var sum: ?Array = null;
        for (0..self.geo.codebooks) |q| {
            const ids = try g.fromSlice(u32, codes[q * n ..][0..n], &.{@intCast(n)});
            const r = try self.audio_embed[q].rows(&g, ids, .float32);
            sum = if (sum) |x| try g.add(x, r) else r;
        }
        return parent.keep(try g.astype(sum.?, self.dt));
    }

    fn layer(self: *const Synth, parent: *Graph, l: *const Layer, x: Array) !Array {
        var g = parent.scope();
        defer g.deinit();
        const geo = self.geo;
        const len = ops.shape(x)[1];
        const hd: c_int = @intCast(geo.head_dim);
        const h = try g.rmsNorm(x, l.in_norm, geo.eps);
        const heads = struct {
            fn f(c: *Graph, y: Array, n: u32, d: c_int, l_: c_int, norm: ?Array, eps: f32, rope: ?f32) !Array {
                var t = try c.reshape(y, &.{ 1, l_, @intCast(n), d });
                if (norm) |w| t = try c.rmsNorm(t, w, eps);
                t = try c.transpose(t, &.{ 0, 2, 1, 3 });
                return if (rope) |base| c.rope(t, d, base, 0) else t;
            }
        }.f;
        const q = try heads(&g, try l.q.forward(&g, h), geo.heads, hd, len, l.q_norm, geo.eps, geo.theta);
        const k = try heads(&g, try l.k.forward(&g, h), geo.kv_heads, hd, len, l.k_norm, geo.eps, geo.theta);
        const v = try heads(&g, try l.v.forward(&g, h), geo.kv_heads, hd, len, null, geo.eps, null);
        const att = try g.sdpa(q, k, v, 1.0 / @sqrt(@as(f32, @floatFromInt(geo.head_dim))), .none);
        const x1 = try g.add(x, try l.o.forward(&g, try g.mergeHeads(att)));
        const h2 = try g.rmsNorm(x1, l.post_norm, geo.eps);
        const mlp = try l.down.forward(&g, try g.mul(try g.silu(try l.gate.forward(&g, h2)), try l.up.forward(&g, h2)));
        return parent.keep(try g.add(x1, mlp));
    }

    /// Log-probabilities [codebooks, t, audio_vocab] (f32) of the last `t` positions of `x` [1, L, hidden].
    fn logProbs(self: *const Synth, parent: *Graph, x0: Array, t: usize) !Array {
        var g = parent.scope();
        defer g.deinit();
        var x = x0;
        for (self.layers) |*l| x = try self.layer(&g, l, x);
        const len = ops.shape(x)[1];
        const h = try g.rmsNorm(try g.sliceAxis(x, 1, len - @as(c_int, @intCast(t)), len), self.norm, self.geo.eps);
        var outs: [config.max_codebooks]Array = undefined;
        for (0..self.geo.codebooks) |q| outs[q] = try self.heads[q].forward(&g, h);
        const logits = try g.astype(try g.concat(outs[0..self.geo.codebooks], 0), .float32);
        return parent.keep(try logSoftmax(&g, logits));
    }

    /// Codes for one segment: `frames` target frames after `ids` (and the reference codes, if any).
    fn generate(self: *const Synth, a: Allocator, ids: []const u32, ref: ?[]const u32, frames: usize, rng: std.Random, progress: Progress, done: *u32, total: u32) ![]u32 {
        const n = self.geo.codebooks;
        const mask = self.geo.audio_vocab - 1;
        const tokens = try a.alloc(u32, n * frames);
        errdefer a.free(tokens);
        @memset(tokens, mask);
        const pred = try a.alloc(u32, n * frames);
        defer a.free(pred);
        const conf = try a.alloc(f32, n * frames);
        defer a.free(conf);

        var seg = Graph.init(a, self.s);
        defer seg.deinit();
        var fixed = std.ArrayList(Array).empty;
        defer fixed.deinit(a);
        try fixed.append(a, try self.embed.rows(&seg, try seg.fromSlice(u32, ids, &.{@intCast(ids.len)}), self.dt));
        if (ref) |r| try fixed.append(a, try self.audioRows(&seg, r, r.len / n));
        try ops.evalMany(fixed.items);

        const plan_k = schedule(n * frames);
        for (plan_k) |k| {
            if (progress.boundary()) return error.Cancelled;
            done.* += 1;
            progress.emit("Generating speech", done.*, total);
            if (k == 0) continue;
            var g = seg.scope();
            defer g.deinit();
            const target = try self.audioRows(&g, tokens, frames);
            try fixed.append(a, target);
            defer _ = fixed.pop();
            const cond = try g.concat(fixed.items, 0);
            const fr: c_int = @intCast(frames);
            const c_lp = try self.logProbs(&g, try g.expandDims(cond, 0), frames);
            const u_lp = try self.logProbs(&g, try g.reshape(target, &.{ 1, fr, @intCast(self.geo.hidden) }), frames);
            const sc = try score(&g, c_lp, u_lp);
            try ops.evalMany(&.{ sc.pred, sc.conf });
            @memcpy(pred, (mlx.mlx_array_data_uint32(sc.pred) orelse return error.NoData)[0..pred.len]);
            @memcpy(conf, (mlx.mlx_array_data_float32(sc.conf) orelse return error.NoData)[0..conf.len]);
            try unmask(a, tokens, pred, conf, frames, k, mask, rng);
        }
        return tokens;
    }

    // ── codec ──

    /// 24 kHz samples for `codes` (codebook-major, `frames` each), owned by `a`.
    fn decode(self: *const Synth, a: Allocator, codes: []const u32, frames: usize) ![]f32 {
        const c = self.codec;
        var g = Graph.init(a, self.s);
        defer g.deinit();
        var x = blk: {
            var s = g.scope();
            defer s.deinit();
            var sum: ?Array = null;
            for (0..self.geo.codebooks) |q| {
                const r = try s.take(c.tables[q], try s.fromSlice(u32, codes[q * frames ..][0..frames], &.{@intCast(frames)}), 0);
                sum = if (sum) |y| try s.add(y, r) else r;
            }
            const y = try s.expandDims(try s.add(sum.?, c.fc2_b), 0);
            break :blk try g.keep(try s.add(try s.conv1d(y, c.conv1_w, 1, 3, 1, 1), c.conv1_b));
        };
        for (c.blocks) |*b| {
            var s = g.scope();
            defer s.deinit();
            const st: c_int = @intCast(b.stride);
            var h = try s.add(try s.convTranspose1d(try snake(&s, x, b.alpha, .float32), b.w, st, @divTrunc(st + 1, 2), 1, @rem(st, 2), 1), b.b);
            for (b.units, dilations) |u, d| {
                var us = s.scope();
                defer us.deinit();
                var y = try us.add(try us.conv1d(try snake(&us, h, u.a1, .float32), u.w1, 1, 3 * d, d, 1), u.b1);
                y = try us.add(try us.conv1d(try snake(&us, y, u.a2, .float32), u.w2, 1, 0, 1, 1), u.b2);
                const next = try s.keep(try us.add(h, y));
                s.drop(h);
                h = next;
            }
            const out = try g.keep(h);
            try ops.eval(out);
            g.drop(x);
            x = out;
        }
        const y = try g.contiguous(try g.add(try g.conv1d(try snake(&g, x, c.alpha, .float32), c.conv2_w, 1, 3, 1, 1), c.conv2_b));
        try ops.eval(y);
        const n: usize = @intCast(ops.shape(y)[1]);
        return a.dupe(f32, (mlx.mlx_array_data_float32(y) orelse return error.NoData)[0..n]);
    }

    // ── a request ──

    /// The speech for `req` as a 24 kHz mono PCM16 WAV, owned by `a`.
    pub fn synthesizeWav(self: *const Synth, a: Allocator, req: Request, progress: Progress) ![]u8 {
        const p = plan(req);
        var prng = std.Random.DefaultPrng.init(req.seed);
        const rng = prng.random();
        var pieces: std.ArrayList([]f32) = .empty;
        defer {
            for (pieces.items) |x| a.free(x);
            pieces.deinit(a);
        }
        var done: u32 = 0;
        if (p.frames <= chunk_threshold) {
            const ids = try self.promptIds(a, req.text, null, req);
            defer a.free(ids);
            const codes = try self.generate(a, ids, null, p.frames, rng, progress, &done, steps);
            defer a.free(codes);
            try pieces.append(a, try self.decode(a, codes, p.frames));
        } else {
            // `_generate_chunked`: chunk 0 plain, every later chunk after it as its reference.
            const chunks = try text.chunk(a, req.text, text.chunkChars(req.text, p.frames, chunk_seconds));
            defer a.free(chunks);
            const total: u32 = @intCast(steps * chunks.len);
            const f0 = text.targetFrames(chunks[0], null, p.speed);
            const ids0 = try self.promptIds(a, chunks[0], null, req);
            defer a.free(ids0);
            const codes0 = try self.generate(a, ids0, null, f0, rng, progress, &done, total);
            defer a.free(codes0);
            try pieces.append(a, try self.decode(a, codes0, f0));
            for (chunks[1..]) |chunk| {
                const f = text.targetFrames(chunk, .{ .text = chunks[0], .frames = @floatFromInt(f0) }, p.speed);
                const ids = try self.promptIds(a, chunk, chunks[0], req);
                defer a.free(ids);
                const codes = try self.generate(a, ids, codes0, f, rng, progress, &done, total);
                defer a.free(codes);
                try pieces.append(a, try self.decode(a, codes, f));
            }
        }
        const joined = try audio.crossFade(a, pieces.items);
        defer a.free(joined);
        const trimmed = try audio.removeSilence(a, joined);
        defer a.free(trimmed);
        const final = try audio.finish(a, trimmed);
        defer a.free(final);
        return wav.encodePcm16Mono(a, final, audio.sample_rate);
    }
};

fn logSoftmax(g: *Graph, x: Array) !Array {
    return g.sub(x, try g.call(mlx.mlx_logsumexp_axis, .{ x, -1, true }));
}

/// `_predict_tokens_with_scoring` at class temperature 0: guided log-probabilities, renormalized, and per position
/// the best non-mask class and its log-probability.
fn score(g: *Graph, c_lp: Array, u_lp: Array) !struct { pred: Array, conf: Array } {
    const z = try g.add(c_lp, try g.mulScalar(try g.sub(c_lp, u_lp), guidance));
    const lp = try logSoftmax(g, z);
    const v = ops.shape(lp)[2];
    const no_mask = try g.sliceAxis(lp, 2, 0, v - 1);
    return .{ .pred = try g.contiguous(try g.argmax(no_mask, -1, false)), .conf = try g.contiguous(try g.max(no_mask, -1, false)) };
}

/// How many cells each step unmasks: `_get_time_steps(0, 1, steps, t_shift)` in f32, each step `ceil` of its share
/// of `total`, the last step the rest.
pub fn schedule(total: usize) [steps]usize {
    var t: [steps + 1]f32 = undefined;
    for (&t, 0..) |*x, i| {
        const u = @as(f32, @floatFromInt(i)) / steps;
        x.* = (t_shift * u) / (1 + (t_shift - 1) * u);
    }
    var out: [steps]usize = undefined;
    var rem = total;
    for (&out, 0..) |*n, i| {
        const share: f64 = @as(f64, @floatFromInt(total)) * (@as(f64, t[i + 1]) - @as(f64, t[i]));
        n.* = if (i == steps - 1) rem else @min(rem, @as(usize, @intFromFloat(@ceil(share))));
        rem -= n.*;
    }
    return out;
}

/// One step's unmasking: each still-masked cell (codebook-major, `frames` a codebook) scores
/// `(conf - penalty * codebook) / temperature + Gumbel noise`; the best `k` take their predicted code.
fn unmask(a: Allocator, tokens: []u32, pred: []const u32, conf: []const f32, frames: usize, k: usize, mask: u32, rng: std.Random) !void {
    const Cand = struct { s: f32, i: u32 };
    const cands = try a.alloc(Cand, tokens.len);
    defer a.free(cands);
    var n: usize = 0;
    for (tokens, conf, 0..) |tok, c, i| {
        const u = rng.float(f32);
        if (tok != mask) continue;
        const q: f32 = @floatFromInt(i / frames);
        const gumbel = -@log(-@log(u + 1e-10) + 1e-10);
        cands[n] = .{ .s = (c - layer_penalty * q) / position_temperature + gumbel, .i = @intCast(i) };
        n += 1;
    }
    std.sort.pdq(Cand, cands[0..n], {}, struct {
        fn before(_: void, x: Cand, y: Cand) bool {
            return x.s > y.s or (x.s == y.s and x.i < y.i);
        }
    }.before);
    for (cands[0..@min(k, n)]) |c| tokens[c.i] = pred[c.i];
}

// ── loading helpers ──

fn nameOf(buf: []u8, comptime fmt: []const u8, args: anytype) ![]const u8 {
    return std.fmt.bufPrint(buf, fmt, args) catch return error.NameTooLong;
}

/// A stored dimension equals `want`.
fn is(d: c_int, want: u32) bool {
    return d >= 0 and @as(u32, @intCast(d)) == want;
}

fn fail(what: []const u8, e: anyerror) anyerror {
    log.err("[omnivoice] {s}: {s}\n", .{ what, @errorName(e) });
    return e;
}

fn readFile(io: std.Io, a: Allocator, dir: []const u8, rel: []const u8) ![]u8 {
    const path = try std.fmt.allocPrint(a, "{s}/{s}", .{ dir, rel });
    return std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(16 << 20)) catch |e| return fail(rel, e);
}

fn arr(w: *const Weights, comptime fmt: []const u8, args: anytype) !Array {
    var buf: [256]u8 = undefined;
    const name = try nameOf(&buf, fmt, args);
    return w.get(name) orelse return fail(name, error.MissingWeight);
}

fn dims(x: Array, want: []const u32) bool {
    const sh = ops.shape(x);
    if (sh.len != want.len) return false;
    for (sh, want) |d, e| if (!is(d, e)) return false;
    return true;
}

/// A 1-D weight of `n`.
fn vec(w: *const Weights, comptime fmt: []const u8, args: anytype, n: u32) !Array {
    const x = try arr(w, fmt, args);
    if (!dims(x, &.{n})) return fail(fmt, error.BadShape);
    return x;
}

/// `<stem>.weight` as [out, in], or its affine triple.
fn proj(w: *const Weights, comptime fmt: []const u8, args: anytype, out: u32, in: u32) !Proj {
    const weight = try arr(w, fmt ++ ".weight", args);
    var buf: [256]u8 = undefined;
    const sc = w.get(try nameOf(&buf, fmt ++ ".scales", args)) orelse {
        if (!dims(weight, &.{ out, in })) return fail(fmt, error.BadShape);
        return .{ .w = weight };
    };
    const bi = w.get(try nameOf(&buf, fmt ++ ".biases", args)) orelse return fail(fmt, error.UnsupportedQuant);
    const qp = params.affineParamsFromGeometry(weight, sc, in) orelse return fail(fmt, error.UnsupportedQuant);
    if (!is(ops.shape(weight)[0], out) or !dims(sc, &.{ out, in / qp.group_size }) or !dims(bi, &.{ out, in / qp.group_size })) return fail(fmt, error.BadShape);
    return .{ .w = weight, .scales = sc, .biases = bi, .bits = qp.bits, .group = qp.group_size };
}

fn f32Of(g: *Graph, x: Array) !Array {
    return g.astype(x, .float32);
}

/// A Snake `alpha` stored [1, ch, 1] as [ch] f32.
fn alphaOf(g: *Graph, w: *const Weights, comptime fmt: []const u8, args: anytype, ch: c_int) !Array {
    const x = try arr(w, fmt, args);
    const sh = ops.shape(x);
    if (sh.len != 3 or sh[0] != 1 or sh[1] != ch or sh[2] != 1) return fail(fmt, error.BadShape);
    return g.reshape(try f32Of(g, x), &.{ch});
}

/// Conv `<stem>.bias` of `ch` channels, f32.
fn biasOf(g: *Graph, w: *const Weights, comptime fmt: []const u8, args: anytype, ch: c_int) !Array {
    const x = try arr(w, fmt ++ ".bias", args);
    const sh = ops.shape(x);
    if (sh.len != 1 or sh[0] != ch) return fail(fmt, error.BadShape);
    return f32Of(g, x);
}

/// Conv1d `<stem>.weight` [out, in, k] as MLX's [out, k, in] f32; `out` null = any.
fn convOf(g: *Graph, w: *const Weights, comptime fmt: []const u8, args: anytype, out: ?c_int, in: c_int, k: c_int) !Array {
    const x = try arr(w, fmt ++ ".weight", args);
    const sh = ops.shape(x);
    if (sh.len != 3 or (out != null and sh[0] != out.?) or sh[1] != in or sh[2] != k) return fail(fmt, error.BadShape);
    return g.transpose(try f32Of(g, x), &.{ 0, 2, 1 });
}

// ── tests ──

const testing = std.testing;

test "omnivoice model: the unmasking schedule matches the reference's shifted steps" {
    // `_get_time_steps(0, 1, 32, 0.1)` with torch's f32 arithmetic, 25 frames x 8 codebooks.
    const want = [_]usize{ 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 4, 4, 5, 5, 6, 7, 8, 10, 13, 16, 22, 32, 34 };
    try testing.expectEqualSlices(usize, &want, &schedule(200));
    var sum: usize = 0;
    for (schedule(7)) |n| sum += n;
    try testing.expectEqual(@as(usize, 7), sum);
}

test "omnivoice model: a step unmasks exactly k still-masked cells with their predictions" {
    const a = testing.allocator;
    var prng = std.Random.DefaultPrng.init(3);
    var tokens = [_]u32{ 9, 9, 4, 9, 9, 9 }; // 2 codebooks x 3 frames, mask 9
    const pred = [_]u32{ 1, 2, 3, 5, 6, 7 };
    const conf = [_]f32{ -1, -2, -3, -1, -2, -3 };
    try unmask(a, &tokens, &pred, &conf, 3, 3, 9, prng.random());
    var unmasked: usize = 0;
    for (tokens, pred, 0..) |t, p, i| {
        if (i == 2) try testing.expectEqual(@as(u32, 4), t) else if (t != 9) {
            try testing.expectEqual(p, t);
            unmasked += 1;
        }
    }
    try testing.expectEqual(@as(usize, 3), unmasked);
    try unmask(a, &tokens, &pred, &conf, 3, 2, 9, prng.random());
    for (tokens) |t| try testing.expect(t != 9);
}

test "omnivoice model: MLX's transposed conv is PyTorch's ConvTranspose1d (padding and output_padding)" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = Graph.init(testing.allocator, s);
    defer g.deinit();
    const x = try g.fromSlice(f32, &.{ 1, 2 }, &.{ 1, 2, 1 });
    const cases = [_]struct { w: []const f32, stride: c_int, want: []const f32 }{
        .{ .w = &.{ 1, 2, 3, 4 }, .stride = 2, .want = &.{ 2, 5, 8, 6 } },
        .{ .w = &.{ 1, 2, 3, 4, 5, 6 }, .stride = 3, .want = &.{ 3, 6, 9, 12, 8, 10 } },
    };
    for (cases) |c| {
        const w = try g.fromSlice(f32, c.w, &.{ 1, @intCast(c.w.len), 1 });
        const y = try g.contiguous(try g.convTranspose1d(x, w, c.stride, @divTrunc(c.stride + 1, 2), 1, @rem(c.stride, 2), 1));
        try ops.eval(y);
        try testing.expectEqualSlices(f32, c.want, (mlx.mlx_array_data_float32(y) orelse return error.NoData)[0..c.want.len]);
        try testing.expectEqual(@as(c_int, @intCast(c.want.len)), ops.shape(y)[1]);
    }
}

/// The log-probabilities a pack's trunk gives one fixed prompt and 5 frames of codes.
fn probe(a: Allocator, engine: *anyopaque) ![]f32 {
    const plugin = @import("plugin.zig");
    const e: *plugin.Engine = @ptrCast(@alignCast(engine));
    const s = e.synth;
    var g = Graph.init(a, s.s);
    defer g.deinit();
    const ids = [_]u32{ 257, 'e', 'n', 258, 261, 'h', 'i', 262 };
    var codes: [8 * 5]u32 = undefined;
    for (&codes, 0..) |*c, i| c.* = @intCast((i * 131) % 1025);
    const x = try g.concat(&.{ try s.embed.rows(&g, try g.fromSlice(u32, &ids, &.{ids.len}), s.dt), try s.audioRows(&g, &codes, 5) }, 0);
    const lp = try g.contiguous(try s.logProbs(&g, try g.expandDims(x, 0), 5));
    try ops.eval(lp);
    return a.dupe(f32, (mlx.mlx_array_data_float32(lp) orelse return error.NoData)[0 .. 8 * 5 * 1025]);
}

/// Bar: every class's probability within 0.01 (a log-prob deep in the tail moves by more).
fn expectClose(a: Allocator, want: *anyopaque, got: *anyopaque) !void {
    const x = try probe(a, want);
    const y = try probe(a, got);
    var worst: f32 = 0;
    for (x, y) |p, q| worst = @max(worst, @abs(@exp(p) - @exp(q)));
    if (!(worst < 0.01)) std.debug.print("max |probability difference| {d}\n", .{worst});
    try testing.expect(worst < 0.01);
}

test "omnivoice model: k2-fsa's layout scores as mlx-community's; an 8-bit pack as its dense twin" {
    const plugin = @import("plugin.zig");
    const Pack = @import("../../sdk/testing/media_pack.zig").MediaPack(plugin);
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const al = arena.allocator();
    var mc = try Pack.openFixture(al, try plugin.fixtureOf(al, .{ .dtype = .F32 }));
    defer mc.close();
    var k2 = try Pack.openFixture(al, try plugin.fixtureOf(al, .{ .k2 = true, .dtype = .F32 }));
    defer k2.close();
    try expectClose(al, mc.engine, k2.engine);
    // f32 norms run the trunk in f32: what is left is the twin's weights rounded to bf16.
    var q8 = try Pack.openFixture(al, try plugin.fixtureOf(al, .{ .bits = 8, .dtype = .F32 }));
    defer q8.close();
    var twin = try Pack.openFixture(al, try plugin.fixtureOf(al, .{ .bits = 8, .twin = true, .dtype = .F32 }));
    defer twin.close();
    const e: *plugin.Engine = @ptrCast(@alignCast(q8.engine));
    try testing.expectEqual(@as(u32, 8), e.synth.layers[0].q.bits);
    try expectClose(al, twin.engine, q8.engine);
}
