//! ACE-Music-V1-Flash's DiT: music tokens (25 Hz, 32768 codes) plus the caption and lyrics to audio latents
//! [frames, 128]. Port of the reference `acemusic/backend/mlx/dit.py` on its whole-song path (`full_context`):
//!
//! - conditions: the caption and the lyrics, each through its own 24-layer causal Qwen3.5 text tower (1024 wide,
//!   4-bit at load as the reference's default `ACEMUSIC_WEIGHT_BITS`), projected to 2048 and followed by the
//!   vocal-reference null token;
//! - per frame, the static features (the silence latent through `src_proj`, the mask embedding, a 5-frame position
//!   mark) and the music-token embedding;
//! - per step, the noisy latent through `target_proj`, `proj_in` over [target; static] plus the music embedding,
//!   the sequence [text; time embedding; audio] through the 24-layer bidirectional backbone (bf16), `proj_out` and
//!   `flow_head` to the velocity;
//! - the AB3 flow solver (`solver.ab3`): a midpoint first step, then AB2, then variable-step AB3, over a linear grid
//!   (the pack's `shift` 1), no guidance (the pack's `cfg_scale` 1).
//!
//! An odd frame count gets one more row (silence, the last token repeated, mask id 0) that takes part in attention,
//! as the reference's full-song recipe does.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const resident = @import("../../sdk/weights/resident.zig");
const tok_mod = @import("../../sdk/tokenizer/tokenizer.zig");
const qwen35 = @import("qwen35.zig");
const w8a8 = @import("../../sdk/blocks/dit/w8a8.zig");

const Graph = ops.Graph;
const Array = ops.Array;
const Tower = qwen35.Tower;
const Embedding = qwen35.Embedding;

pub const LATENT = 128;
pub const CAPTION_TOKENS = 512;
pub const LYRIC_TOKENS = 2048;
/// Frames per position mark (`time_embed`): one mark every 5 frames, 0 between them.
const MARK_EVERY = 5;

pub const Sampler = struct {
    shift: f64 = 1.0,
    cfg_scale: f64 = 1.0,
};

/// A PyTorch Linear with bias, applied as the reference's `mx.addmm(b, x, w.T)`.
const Affine = struct {
    w: Array,
    b: Array,

    fn load(own: *qwen35.Owner, w: *resident.Weights, comptime name: []const u8) !Affine {
        return .{ .w = try own.takeAs(w, name ++ ".weight", .bfloat16), .b = try own.takeAs(w, name ++ ".bias", .bfloat16) };
    }

    fn apply(f: *const Affine, g: *Graph, x: Array) !Array {
        return g.call(mlx.mlx_addmm, .{ f.b, x, try g.transpose(f.w, &.{ 1, 0 }), 1.0, 1.0 });
    }
};

pub const Dit = struct {
    a: std.mem.Allocator,
    s: mlx.mlx_stream,
    own: qwen35.Owner,
    sampler: Sampler,
    prompt: Tower,
    lyric: Tower,
    backbone: Tower,
    embed_prompt: Embedding,
    embed_lyric: Embedding,
    tok: tok_mod.Tokenizer,
    /// [10000, 128] f32
    silence: Array,
    src_proj: Affine,
    target_proj: Affine,
    /// proj_in [2048, 8192] (one frame per token) and its bias
    proj_in: Affine,
    /// proj_out [2048, 2048], applied as `hidden @ w` (no transpose), and its bias
    proj_out_w: Array,
    proj_out_b: Array,
    t_embed0: Affine,
    t_embed2: Affine,
    flow_head: Affine,
    prompt_proj: Affine,
    lyric_proj: Affine,
    mask_embed: Array,
    time_embed: Array,
    music_embed: Array,
    music_proj: Array,
    /// [1, 2048]
    vocal_null: Array,
    /// Music codes the token table holds (32768).
    codes: u32,

    /// `dir` is the pack's `dit/` folder; `text_bits` 4, 8 or 16 (16: the text towers stay bf16).
    pub fn load(io: std.Io, a: std.mem.Allocator, dir: []const u8, text_bits: c_int, s: mlx.mlx_stream) !*Dit {
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const ar = arena.allocator();
        const cfg_text = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(ar, &.{ dir, "config.json" }), ar, .limited(1 << 20));
        const cfg = std.json.parseFromSliceLeaky(std.json.Value, ar, cfg_text, .{}) catch return error.BadDitConfig;
        if (cfg != .object) return error.BadDitConfig;
        const tower_v = cfg.object.get("tower") orelse return error.BadDitConfig;
        const text_v = cfg.object.get("text_tower") orelse return error.BadDitConfig;
        if (cfg.object.get("patch_size")) |p| if (p != .integer or p.integer != 1) return error.UnsupportedPatchSize;
        var sampler: Sampler = .{};
        if (cfg.object.get("sampler")) |sv| sampler = std.json.parseFromValueLeaky(Sampler, ar, sv, .{ .ignore_unknown_fields = true }) catch return error.BadDitConfig;
        const geo = try qwen35.Geometry.parse(ar, tower_v);
        const text_geo = try qwen35.Geometry.parse(ar, text_v);
        const bits: c_int = if (text_bits == 16) 0 else text_bits;

        var w = try resident.loadWeightsFile(a, dir, "weights.safetensors");
        defer w.deinit();
        const d = try a.create(Dit);
        errdefer a.destroy(d);
        d.* = undefined;
        d.a = a;
        d.s = s;
        d.sampler = sampler;
        d.own = .{ .a = a, .s = s };
        errdefer d.own.deinit();
        d.prompt = try Tower.load(a, &w, text_geo, "prompt_encoder.transformer.", "prompt_encoder.norm.weight", bits, false, s);
        errdefer d.prompt.deinit();
        d.lyric = try Tower.load(a, &w, text_geo, "lyrics_encoder.transformer.", "lyrics_encoder.norm.weight", bits, false, s);
        errdefer d.lyric.deinit();
        d.backbone = try Tower.load(a, &w, geo, "model.transformer.", "model.final_norm.weight", 0, true, s);
        errdefer d.backbone.deinit();
        d.embed_prompt = try Embedding.load(&d.own, &w, "prompt_encoder.embed_tokens.weight", bits);
        d.embed_lyric = try Embedding.load(&d.own, &w, "lyrics_encoder.embed_tokens.weight", bits);
        {
            const sil = try qwen35.take(&w, "silence_latents");
            defer _ = mlx.mlx_array_free(sil);
            const sh = ops.shape(sil);
            if (sh.len != 3 or sh[0] != 1 or sh[2] != LATENT) return error.BadDitWeights;
            var g = Graph.init(a, s);
            defer g.deinit();
            d.silence = try d.own.adopt(g.escape(try g.astype(try g.reshape(sil, &.{ sh[1], LATENT }), .float32)));
        }
        d.src_proj = try Affine.load(&d.own, &w, "model.src_proj");
        d.target_proj = try Affine.load(&d.own, &w, "model.target_proj");
        d.t_embed0 = try Affine.load(&d.own, &w, "model.t_embed.mlp.0");
        d.t_embed2 = try Affine.load(&d.own, &w, "model.t_embed.mlp.2");
        d.flow_head = try Affine.load(&d.own, &w, "model.flow_head");
        d.prompt_proj = try Affine.load(&d.own, &w, "model.prompt_proj");
        d.lyric_proj = try Affine.load(&d.own, &w, "model.lyric_proj");
        d.proj_in = .{ .w = try d.squeezeLast(&w, "model.proj_in.weight"), .b = try d.own.takeAs(&w, "model.proj_in.bias", .bfloat16) };
        d.proj_out_w = try d.squeezeLast(&w, "model.proj_out.weight");
        d.proj_out_b = try d.own.takeAs(&w, "model.proj_out.bias", .bfloat16);
        d.mask_embed = try d.own.takeAs(&w, "model.embeddings.mask_embed.weight", .bfloat16);
        d.time_embed = try d.own.takeAs(&w, "model.embeddings.time_embed.weight", .bfloat16);
        d.music_embed = try d.own.takeAs(&w, "model.embeddings.ace_music_token_embed.weight", .bfloat16);
        d.music_proj = try d.own.takeAs(&w, "model.embeddings.ace_music_token_proj.weight", .bfloat16);
        {
            const nt = try qwen35.take(&w, "model.vocal_ref_encoder.null_token");
            defer _ = mlx.mlx_array_free(nt);
            var g = Graph.init(a, s);
            defer g.deinit();
            d.vocal_null = try d.own.adopt(g.escape(try g.astype(try g.reshape(nt, &.{ 1, geo.hidden }), .bfloat16)));
        }
        d.codes = @intCast(ops.shape(d.music_embed)[0]);
        if (d.codes == 0 or ops.shape(d.proj_in.w)[1] != 4 * geo.hidden) return error.BadDitWeights;
        const tok_dir = try std.fs.path.join(ar, &.{ dir, "tokenizer" });
        d.tok = try tok_mod.loadTokenizerAny(io, a, tok_dir);
        return d;
    }

    pub fn deinit(d: *Dit) void {
        d.tok.deinit();
        d.backbone.deinit();
        d.lyric.deinit();
        d.prompt.deinit();
        d.own.deinit();
        d.a.destroy(d);
    }

    /// A [out, in, 1] convolution-shaped weight as [out, in] bf16.
    fn squeezeLast(d: *Dit, w: *resident.Weights, name: []const u8) !Array {
        const x = try qwen35.take(w, name);
        defer _ = mlx.mlx_array_free(x);
        const sh = ops.shape(x);
        if (sh.len != 3 or sh[2] != 1) return error.UnsupportedPatchSize;
        var g = Graph.init(d.a, d.s);
        defer g.deinit();
        return d.own.adopt(g.escape(try g.contiguous(try g.astype(try g.reshape(x, &.{ sh[0], sh[1] }), .bfloat16))));
    }

    pub const Text = enum { caption, lyrics };

    /// One condition text through its tower: [n, 1024] (bf16), the caller frees it.
    pub fn encodeText(d: *const Dit, a: std.mem.Allocator, which: Text, text: []const u8) !Array {
        const all = try d.tok.encode(a, text);
        defer a.free(all);
        const limit: usize = if (which == .caption) CAPTION_TOKENS else LYRIC_TOKENS;
        const ids = all[0..@min(all.len, limit)];
        if (ids.len == 0) return error.EmptyCondition;
        var g = Graph.init(a, d.s);
        defer g.deinit();
        const ids_arr = try g.fromSlice(u32, ids, &.{@intCast(ids.len)});
        const emb = switch (which) {
            .caption => &d.embed_prompt,
            .lyrics => &d.embed_lyric,
        };
        const tower = switch (which) {
            .caption => &d.prompt,
            .lyrics => &d.lyric,
        };
        const x = try g.expandDims(try emb.lookup(&g, ids_arr), 0);
        const y = try tower.forward(&g, x, .causal);
        const out = try g.reshape(y, &.{ @intCast(ids.len), ops.shape(y)[2] });
        try ops.eval(out);
        return g.escape(out);
    }

    pub const Progress = struct {
        ctx: ?*anyopaque = null,
        /// Called after each model evaluation with (done, total); an error stops the sampler.
        step: ?*const fn (ctx: ?*anyopaque, done: u32, total: u32) anyerror!void = null,
    };

    /// The whole song: `codes` (one per 25 Hz frame), the formatted caption and lyrics conditions, `steps` solver
    /// intervals (AB3: one more model evaluation). Returns the latents [frames * 128] f32 (caller frees).
    pub fn generate(d: *const Dit, a: std.mem.Allocator, codes: []const u32, caption: []const u8, lyrics: []const u8, seed: u64, steps: u32, progress: Progress) ![]f32 {
        if (codes.len == 0 or steps == 0) return error.InvalidDitWindow;
        for (codes) |c| if (c >= d.codes) return error.InvalidMusicToken;
        if (d.sampler.cfg_scale != 1.0) return error.GuidanceUnsupported;
        defer w8a8.dropMemo(); // the int8 route's last activation is not weights
        const frames = codes.len;
        const model_frames = frames + frames % 2;
        const mf: c_int = @intCast(model_frames);

        const prompt = try d.encodeText(a, .caption, caption);
        defer _ = mlx.mlx_array_free(prompt);
        const lyric = try d.encodeText(a, .lyrics, lyrics);
        defer _ = mlx.mlx_array_free(lyric);

        var g = Graph.init(a, d.s);
        defer g.deinit();

        // Per-frame host tables: the silence row, the mask id, the position mark, the music code.
        const rows = try a.alloc(i32, model_frames);
        defer a.free(rows);
        const mask_ids = try a.alloc(i32, model_frames);
        defer a.free(mask_ids);
        const marks = try a.alloc(i32, model_frames);
        defer a.free(marks);
        const code_ids = try a.alloc(i32, model_frames);
        defer a.free(code_ids);
        const silence_len: usize = @intCast(ops.shape(d.silence)[0]);
        if ((model_frames - 1) / MARK_EVERY + 1 >= @as(usize, @intCast(ops.shape(d.time_embed)[0]))) return error.SongTooLong;
        const valid = try a.alloc(f32, model_frames);
        defer a.free(valid);
        for (0..model_frames) |p| {
            rows[p] = @intCast(p % silence_len);
            mask_ids[p] = @intFromBool(p < frames);
            marks[p] = if (p % MARK_EVERY == 0) @intCast(p / MARK_EVERY + 1) else 0;
            code_ids[p] = @intCast(codes[@min(p, frames - 1)]);
            valid[p] = if (p < frames) 1 else 0;
        }
        const source = try g.take(d.silence, try g.fromSlice(i32, rows, &.{mf}), 0);
        const static = try g.concat(&.{
            try d.src_proj.apply(&g, try g.astype(source, .bfloat16)),
            try g.take(d.mask_embed, try g.fromSlice(i32, mask_ids, &.{mf}), 0),
            try g.take(d.time_embed, try g.fromSlice(i32, marks, &.{mf}), 0),
        }, 1);
        const music_rows = try g.take(d.music_embed, try g.fromSlice(i32, code_ids, &.{mf}), 0);
        const music = try g.matmul(music_rows, try g.transpose(d.music_proj, &.{ 1, 0 }));
        const text = try g.concat(&.{ try d.prompt_proj.apply(&g, prompt), try d.lyric_proj.apply(&g, lyric), d.vocal_null }, 0);
        const text_len = ops.shape(text)[0];
        const seq_len = text_len + 1 + mf;
        // Every row is valid on the whole-song path: no masked rows, the odd GDN layers read the whole sequence
        // reversed.
        const attention = try g.zeros(&.{ 1, 1, 1, seq_len }, .bfloat16);
        const reverse = try a.alloc(i32, @intCast(seq_len));
        defer a.free(reverse);
        for (reverse, 0..) |*r, i| r.* = seq_len - 1 - @as(i32, @intCast(i));
        const reverse_arr = try g.fromSlice(i32, reverse, &.{seq_len});
        const valid_arr = try g.fromSlice(f32, valid, &.{ mf, 1 });
        // The song's own rows start from seeded noise; the padding row starts, and stays, at silence.
        const key = try g.adopt(blk: {
            var k = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_random_key(&k, seed));
            break :blk k;
        });
        const noise = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ @intCast(frames), LATENT }, 2, mlx.mlx_dtype.float32, 0, 1, key });
        var state = if (model_frames > frames) try g.concat(&.{ noise, try g.sliceAxis(source, 0, @intCast(frames), mf) }, 0) else noise;
        try ops.evalMany(&.{ static, music, text, attention, reverse_arr, valid_arr, state });

        const ctx: Context = .{ .d = d, .static = static, .music = music, .text = text, .mask = attention, .reverse = reverse_arr, .valid = valid_arr, .audio_start = text_len + 1 };

        // grid: linspace(1, 0, steps + 1) in f32, then the shift (identity at 1).
        const grid = try a.alloc(f64, steps + 1);
        defer a.free(grid);
        const shift: f32 = @floatCast(d.sampler.shift);
        for (grid, 0..) |*t, i| {
            const lin: f32 = 1.0 - @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(steps));
            t.* = (shift * lin) / (1.0 + (shift - 1.0) * lin);
        }

        const total = steps + 1;
        var done: u32 = 0;
        // AB3: history newest first, at most 3 (time, velocity).
        var hist_t: [3]f64 = undefined;
        var hist_v: [3]Array = undefined;
        var hist_n: usize = 0;
        var keep = g.scope();
        defer keep.deinit();
        // The first state is `g`'s; every later one is `keep`'s and is freed once replaced.
        var state_kept = false;
        for (0..steps) |index| {
            const current = grid[index];
            const following = grid[index + 1];
            const h = current - following;
            var step_g = keep.scope();
            defer step_g.deinit();
            var value = try ctx.velocity(&step_g, state, current);
            try ops.eval(value);
            done += 1;
            if (progress.step) |f| try f(progress.ctx, done, total);
            // Shift the history (the oldest of three falls out) and record this step's velocity.
            if (hist_n == 3) keep.drop(hist_v[2]);
            const n: usize = @min(hist_n + 1, 3);
            var j: usize = n - 1;
            while (j > 0) : (j -= 1) {
                hist_t[j] = hist_t[j - 1];
                hist_v[j] = hist_v[j - 1];
            }
            hist_t[0] = current;
            hist_v[0] = try keep.keep(value);
            hist_n = n;
            if (index == 0) {
                const mid = try update(&step_g, state, value, h / 2);
                value = try ctx.velocity(&step_g, mid, current - h / 2);
                try ops.eval(value);
                done += 1;
                if (progress.step) |f| try f(progress.ctx, done, total);
            } else {
                var weights: [3]f64 = undefined;
                abWeights(hist_t[0..n], current, following, weights[0..n]);
                // Python's sum(): 0 + w0 * v0 + w1 * v1 (+ w2 * v2), each term in f32.
                var acc = try step_g.mulScalar(hist_v[0], @floatCast(weights[0]));
                for (1..n) |i| acc = try step_g.add(acc, try step_g.mulScalar(hist_v[i], @floatCast(weights[i])));
                value = acc;
            }
            const next = try update(&step_g, state, value, h);
            try ops.eval(next);
            const previous = state;
            state = try keep.keep(next);
            if (state_kept) keep.drop(previous);
            state_kept = true;
        }
        const out = try g.contiguous(try g.sliceAxis(state, 0, 0, @intCast(frames)));
        try ops.eval(out);
        const data = (mlx.mlx_array_data_float32(out) orelse return error.NoData)[0 .. frames * LATENT];
        return a.dupe(f32, data);
    }
};

const Context = struct {
    d: *const Dit,
    static: Array,
    music: Array,
    text: Array,
    mask: Array,
    reverse: Array,
    valid: Array,
    audio_start: c_int,

    /// The masked velocity in f32 (the reference's `velocity` with no guidance).
    fn velocity(c: *const Context, parent: *Graph, x: Array, time: f64) !Array {
        var g = parent.scope();
        defer g.deinit();
        const t = try g.scalar(@floatCast(time), .float32);
        const pred = try c.forward(&g, x, t);
        return parent.keep(try g.mul(try g.astype(pred, .float32), c.valid));
    }

    /// The reference `_forward`: latent [frames, 128] (f32) and the time (f32 scalar) -> velocity [frames, 128].
    fn forward(c: *const Context, parent: *Graph, latent: Array, time: Array) !Array {
        const d = c.d;
        var g = parent.scope();
        defer g.deinit();
        const frames = ops.shape(latent)[0];
        const target = try d.target_proj.apply(&g, try g.astype(latent, .bfloat16));
        const patches = try g.concat(&.{ target, c.static }, 1);
        const audio = try g.add(try d.proj_in.apply(&g, patches), c.music);
        // Sinusoidal time embedding over 128 frequencies, t in [0, 1].
        const idx = try g.arange(0, 128, 1, .float32);
        const freqs = try g.exp(try g.div(try g.mulScalar(idx, @floatCast(-@log(10000.0))), try g.scalar(128, .float32)));
        const theta = try g.mul(time, freqs);
        const temb0 = try g.astype(try g.expandDims(try g.concat(&.{ try g.cos(theta), try g.sin(theta) }, 0), 0), .bfloat16);
        const temb = try d.t_embed2.apply(&g, try g.silu(try d.t_embed0.apply(&g, temb0)));
        const sequence = try g.expandDims(try g.concat(&.{ c.text, temb, audio }, 0), 0);
        const hidden = try d.backbone.forward(&g, sequence, .{ .bidi = .{ .mask = c.mask, .reverse = c.reverse, .audio_start = c.audio_start } });
        const seq_len = ops.shape(hidden)[1];
        const rows = try g.reshape(try g.sliceAxis(hidden, 1, seq_len - frames, seq_len), &.{ frames, ops.shape(hidden)[2] });
        const expanded = try g.call(mlx.mlx_addmm, .{ d.proj_out_b, rows, d.proj_out_w, 1.0, 1.0 });
        return parent.keep(try d.flow_head.apply(&g, expanded));
    }
};

/// state - delta * value (delta a python float in the reference: an f32 scalar here).
fn update(g: *Graph, state: Array, value: Array, delta: f64) !Array {
    return g.sub(state, try g.mulScalar(value, @floatCast(delta)));
}

/// The reference `ab_weights`: integrate the Lagrange interpolant through `nodes` over [start, end] with two-point
/// Gauss-Legendre quadrature, halved.
pub fn abWeights(nodes: []const f64, start: f64, end: f64, out: []f64) void {
    const middle = (start + end) / 2;
    const half = (start - end) / 2;
    const quad = [2]f64{ middle - half / @sqrt(3.0), middle + half / @sqrt(3.0) };
    for (nodes, 0..) |node, index| {
        var total: f64 = 0;
        for (quad) |point| {
            var prod: f64 = 1;
            for (nodes, 0..) |other, j| if (j != index) {
                prod *= (point - other) / (node - other);
            };
            total += prod;
        }
        out[index] = total / 2;
    }
}

// ── tests ──

const testing = std.testing;

test "acemusic dit: AB weights integrate polynomials exactly" {
    // Two nodes: the AB2 weights over a uniform grid are (3/2, -1/2).
    var w2: [2]f64 = undefined;
    abWeights(&.{ 1.0, 2.0 }, 1.0, 0.0, &w2);
    try testing.expectApproxEqAbs(@as(f64, 1.5), w2[0], 1e-12);
    try testing.expectApproxEqAbs(@as(f64, -0.5), w2[1], 1e-12);
    // Three nodes: AB3's (23, -16, 5) / 12.
    var w3: [3]f64 = undefined;
    abWeights(&.{ 2.0, 3.0, 4.0 }, 2.0, 1.0, &w3);
    try testing.expectApproxEqAbs(@as(f64, 23.0 / 12.0), w3[0], 1e-12);
    try testing.expectApproxEqAbs(@as(f64, -16.0 / 12.0), w3[1], 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 5.0 / 12.0), w3[2], 1e-12);
}

const oracle = @import("oracle.zig");

// Env-gated oracle: ACEMUSIC_TEST_MODEL + ACEMUSIC_DIT_*, fed by tests/dump_acemusic_fixtures.py.

test "acemusic dit oracle: four AB3 steps over seeded codes match the reference latents" {
    const a = testing.allocator;
    const caption = try oracle.bytes(a, .ACEMUSIC_DIT_CAPTION);
    defer a.free(caption);
    const lyrics = try oracle.bytes(a, .ACEMUSIC_DIT_LYRICS);
    defer a.free(lyrics);
    const raw_codes = try oracle.raw(i32, a, .ACEMUSIC_DIT_CODES);
    defer a.free(raw_codes);
    const want = try oracle.raw(f32, a, .ACEMUSIC_DIT_LATENTS);
    defer a.free(want);
    const codes = try a.alloc(u32, raw_codes.len);
    defer a.free(codes);
    for (codes, raw_codes) |*c, r| c.* = @intCast(r);
    const dir = try oracle.part(a, "dit");
    defer a.free(dir);
    const io = std.Io.Threaded.global_single_threaded.io();
    const d = try Dit.load(io, a, dir, 4, mlx.mlx_default_gpu_stream_new());
    defer d.deinit();
    const got = try d.generate(a, codes, caption, lyrics, 7, 4, .{});
    defer a.free(got);
    try oracle.expectClose(got, want, 0.999, 0.005, "dit latents");
}

// The lossy int8 route against the same pack's bf16 forward, and its resident bill. ACEMUSIC_TEST_MODEL.
test "acemusic dit: the w8a8 route stays within its bar of the bf16 forward and its resident bill" {
    if (!@import("../../mlx/device.zig").naxAvailable()) return error.SkipZigTest;
    const a = testing.allocator;
    const caption = try oracle.bytes(a, .ACEMUSIC_DIT_CAPTION);
    defer a.free(caption);
    const lyrics = try oracle.bytes(a, .ACEMUSIC_DIT_LYRICS);
    defer a.free(lyrics);
    const raw_codes = try oracle.raw(i32, a, .ACEMUSIC_DIT_CODES);
    defer a.free(raw_codes);
    const codes = try a.alloc(u32, raw_codes.len);
    defer a.free(codes);
    for (codes, raw_codes) |*c, r| c.* = @intCast(r);
    const dir = try oracle.part(a, "dit");
    defer a.free(dir);
    const io = std.Io.Threaded.global_single_threaded.io();
    const prev = w8a8.w8a8State().enabled;
    defer w8a8.w8a8State().enabled = prev;
    var out: [2][]f32 = undefined;
    var held: [2]usize = undefined;
    for ([_]bool{ false, true }, &out, &held) |on, *o, *h| {
        w8a8.w8a8State().enabled = on;
        var before: usize = 0;
        _ = mlx.mlx_get_active_memory(&before);
        const d = try Dit.load(io, a, dir, 4, mlx.mlx_default_gpu_stream_new());
        defer d.deinit();
        var after: usize = 0;
        _ = mlx.mlx_get_active_memory(&after);
        h.* = after -| before;
        o.* = try d.generate(a, codes, caption, lyrics, 7, 4, .{});
    }
    defer for (out) |o| a.free(o);
    try testing.expect(!std.mem.eql(f32, out[0], out[1])); // the route engaged
    try oracle.expectClose(out[1], out[0], 0.997, 0.02, "dit w8a8");
    try w8a8.expectBilled(held[0], held[1], try w8a8.billedDelta(io, dir, &.{"weights.safetensors"}));
}
