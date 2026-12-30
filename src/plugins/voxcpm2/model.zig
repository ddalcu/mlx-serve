//! VoxCPM2 autoregression. Marker embeddings delimit the optional reference.
//! Only audio positions pass through finite scalar quantization.
const std = @import("std");
const abi = @import("../../abi/media.zig");
const ops = @import("../../mlx/ops.zig");
const mlx = @import("../../mlx/ffi.zig");
const tokenizer = @import("../../sdk/tokenizer/tokenizer.zig");
const load = @import("../../sdk/weights/load.zig");
const config = @import("config.zig");
const weights = @import("weights.zig");
const mini = @import("minicpm.zig");
const vae_mod = @import("vae.zig");
const flow = @import("flow.zig");
const Projection = weights.Projection;
const A = ops.Array;
const G = ops.Graph;

pub const Options = struct { seed: u64 = 0, max_tokens: u32 = 600, steps: usize = 10 };

const Hidden = struct { lm: A, res: A };
const Sequence = struct { mu: A, patches: A, truncated: bool };

const Prompt = struct {
    tokens: [1024]u32 = @splat(0),
    flags: [1024]bool = @splat(false),
    len: usize,

    fn make(ids: []const u32, refs: usize) !Prompt {
        const prefix = if (refs == 0) 0 else refs + 2;
        const n = prefix + ids.len + 1;
        if (n > 1024) return error.PromptTooLong;
        var p = Prompt{ .len = n };
        if (refs > 0) {
            p.tokens[0] = 103;
            @memset(p.flags[1 .. 1 + refs], true);
            p.tokens[1 + refs] = 104;
        }
        @memcpy(p.tokens[prefix..][0..ids.len], ids);
        p.tokens[n - 1] = 101;
        return p;
    }
};

pub const Network = struct {
    embed: Projection,
    base: mini.Stack,
    residual: mini.Stack,
    special: A,
    encoder: mini.Stack,
    features: Projection,
    enc_to_lm: Projection,
    fsq_in: Projection,
    fsq_out: Projection,
    fuse: Projection,
    lm_to_dit: Projection,
    res_to_dit: Projection,
    stop: Projection,
    head: Projection,
    solver: flow.Flow,
    vae: vae_mod.Vae,

    pub fn bind(b: weights.Binder, c: config.Config) !Network {
        const h: c_int = c.lm_config.hidden_size;
        const kv: c_int = c.lm_config.num_key_value_heads;
        const d: c_int = c.dit_config.hidden_dim;
        const e: c_int = c.encoder_config.hidden_dim;
        const latent: c_int = c.scalar_quantization_latent_dim;
        var res = c.base();
        res.num_layers = c.residual_lm_num_layers;
        return .{
            .embed = try b.proj("base_lm.embed_tokens", @intCast(c.lm_config.vocab_size), h, false),
            .base = try .bind(b, "base_lm", c.base(), kv, true),
            .residual = try .bind(b, "residual_lm", res, kv, false),
            .special = try b.tensor("feat_encoder", "special_token", &.{ 1, 1, 1, e }, .bfloat16),
            .encoder = try .bind(b, "feat_encoder.encoder", c.encoder_config, kv, true),
            .features = try b.proj("feat_encoder.in_proj", e, 64, true),
            .enc_to_lm = try b.proj("enc_to_lm_proj", h, e, true),
            .fsq_in = try b.proj("fsq_layer.in_proj", latent, h, true),
            .fsq_out = try b.proj("fsq_layer.out_proj", h, latent, true),
            .fuse = try b.proj("fusion_concat_proj", h, h * 2, true),
            .lm_to_dit = try b.proj("lm_to_dit_proj", d, h, true),
            .res_to_dit = try b.proj("res_to_dit_proj", d, h, true),
            .stop = try b.proj("stop_proj", h, h, true),
            .head = try b.proj("stop_head", 2, h, false),
            .solver = try .bind(b, c),
            .vae = try .bind(b, c),
        };
    }

    fn encodePatches(self: *const Network, parent: *G, patches: A) !A {
        var g = parent.scope();
        defer g.deinit();
        const x = try self.features.apply(&g, try g.astype(patches, .bfloat16));
        const n = ops.shape(x)[0];
        const d = ops.shape(x)[2];
        const cls = try g.broadcast(try g.reshape(self.special, &.{ 1, 1, d }), &.{ n, 1, d });
        const h = try self.encoder.forward(&g, try g.concat(&.{ cls, x }, 1), null);
        const first = try g.reshape(try g.sliceAxis(h, 1, 0, 1), &.{ 1, n, d });
        return parent.keep(try self.enc_to_lm.apply(&g, first));
    }

    fn quantize(self: *const Network, g: *G, x: A) !A {
        const latent = try g.tanh(try self.fsq_in.apply(g, x));
        const rounded = try g.call(mlx.mlx_round, .{ try g.mulScalar(latent, 9), 0 });
        return self.fsq_out.apply(g, try g.div(rounded, try g.scalarLike(latent, 9)));
    }

    fn advance(self: *const Network, parent: *G, base: *mini.Cache, res: *mini.Cache, input: A, audio: A, mask: ?A) !Hidden {
        var g = parent.scope();
        defer g.deinit();
        const raw = try self.base.forward(&g, input, base);
        const fsq = try self.quantize(&g, raw);
        const enc = if (mask) |m| try g.where(m, fsq, raw) else fsq;
        const fused = try self.fuse.apply(&g, try g.concat(&.{ enc, audio }, 2));
        const residual = try self.residual.forward(&g, fused, res);
        const n = ops.shape(raw)[1];
        return .{
            .lm = try parent.keep(try g.sliceAxis(enc, 1, n - 1, n)),
            .res = try parent.keep(try g.sliceAxis(residual, 1, n - 1, n)),
        };
    }

    fn prefill(self: *const Network, parent: *G, base: *mini.Cache, res: *mini.Cache, ids: []const u32, reference: ?A) !Hidden {
        var g = parent.scope();
        defer g.deinit();
        const refs: usize = if (reference) |x| @intCast(ops.shape(x)[0]) else 0;
        const prompt = try Prompt.make(ids, refs);
        const n = prompt.len;
        const text = try self.embed.lookup(&g, try g.fromSlice(u32, prompt.tokens[0..n], &.{ 1, @intCast(n) }));
        // Keep the encoder batch identical to mlx-audio. Omitting masked rows
        // changes BF16 GEMM rounding in the audio rows consumed by the LM.
        const zeros = try g.zeros(ops.shape(text), .bfloat16);
        const mask = try g.fromSlice(bool, prompt.flags[0..n], &.{ 1, @intCast(n), 1 });
        const audio = if (reference) |x| try g.where(mask, try self.encodePatches(&g, try g.padAxis(x, 0, 1, @intCast(ids.len + 2))), zeros) else zeros;
        return self.advance(parent, base, res, try g.where(mask, audio, text), audio, mask);
    }
};

pub const Model = struct {
    arena: std.heap.ArenaAllocator,
    w: load.Weights,
    tok: tokenizer.Tokenizer,
    net: Network,
    stream: mlx.mlx_stream,
    vocab: u32,

    pub fn init(io: std.Io, a: std.mem.Allocator, path: []const u8, s: mlx.mlx_stream) !Model {
        var arena = std.heap.ArenaAllocator.init(a);
        errdefer arena.deinit();
        const tmp = arena.allocator();
        const path_cfg = try std.fmt.allocPrint(tmp, "{s}/config.json", .{path});
        const cfg = try config.parse(tmp, try std.Io.Dir.cwd().readFileAlloc(io, path_cfg, tmp, .limited(1 << 20)));
        var w = try load.loadWeightsOpt(io, a, path, .{ .keep_f16 = true });
        errdefer w.deinit();
        const net = try Network.bind(.{ .a = tmp, .weights = &w }, cfg);
        const tok = try @import("../../sdk/tokenizer/load.zig").loadTokenizerAny(io, a, path);
        return .{ .arena = arena, .w = w, .tok = tok, .net = net, .stream = s, .vocab = cfg.lm_config.vocab_size };
    }

    pub fn deinit(m: *Model) void {
        m.tok.deinit();
        m.w.deinit();
        m.arena.deinit();
    }

    pub fn tokenize(m: *const Model, a: std.mem.Allocator, text: []const u8, direction: []const u8) ![]const u32 {
        const prompt = if (direction.len == 0) text else try std.fmt.allocPrint(a, "({s}){s}", .{ direction, text });
        // The pack uses an unconditional Prepend normalizer before replacing spaces.
        const normalized = if (m.tok.tok_type == .sentencepiece_bpe) try std.mem.concat(a, u8, &.{ "▁", prompt }) else prompt;
        const ids = try m.tok.encode(a, normalized);
        var out: std.ArrayList(u32) = .empty;
        for (ids) |id| {
            if (m.tok.tokenSpelling(id)) |spelling| {
                const clean = if (std.mem.startsWith(u8, spelling, "▁")) spelling[3..] else spelling;
                if (multiHan(clean)) {
                    var i: usize = 0;
                    while (i < clean.len) : (i += 3) try out.append(a, m.tok.vocab.get(clean[i..][0..3]) orelse 0);
                    continue;
                }
            }
            try out.append(a, id);
        }
        for (out.items) |id| if (id >= m.vocab) return error.InvalidToken;
        if (out.items.len == 0 or out.items.len > 1023) return error.PromptTooLong;
        return out.items;
    }

    pub fn generate(m: *const Model, parent: *G, ids: []const u32, reference: ?A, opt: Options, progress: ?*const abi.Progress) !Sequence {
        const net = &m.net;
        var g = parent.scope();
        defer g.deinit();
        var lm: mini.Cache = .{};
        defer lm.deinit();
        var res: mini.Cache = .{};
        defer res.deinit();
        var h = try net.prefill(&g, &lm, &res, ids, reference);
        try ops.evalMany(&.{ h.lm, h.res });
        try vae_mod.boundary(progress);
        var key = try g.call(mlx.mlx_random_key, .{opt.seed});
        const sched = try net.solver.schedule(&g, opt.steps);
        var previous = try g.zeros(&.{ 1, 4, 64 }, .bfloat16);
        var patches: [600]A = undefined;
        var mu0: A = undefined;
        for (0..opt.max_tokens) |i| {
            var step = g.scope();
            defer step.deinit();
            if (progress) |p| p.report(p.ctx, .of("Generating"), @intCast(i + 1), opt.max_tokens);
            try vae_mod.boundary(progress);
            const mu = try step.concat(&.{ try net.lm_to_dit.apply(&step, h.lm), try net.res_to_dit.apply(&step, h.res) }, 2);
            if (i == 0) mu0 = try parent.keep(mu);
            const keys = try g.splitKey(key);
            key = keys[0];
            const patch = try net.solver.sample(&step, keys[1], mu, previous, &sched, progress);
            const logits = try net.head.apply(&step, try step.silu(try net.stop.apply(&step, h.lm)));
            const stop = try step.argmax(logits, -1, false);
            try ops.evalMany(&.{ patch, stop });
            patches[i] = try g.keep(patch);
            previous = patches[i];
            const eos = i > 2 and mlx.mlx_array_data_uint32(stop).?[0] == 1;
            if (eos or i + 1 == opt.max_tokens) {
                return .{
                    .mu = mu0,
                    .patches = try parent.keep(try g.concat(patches[0 .. i + 1], 0)),
                    .truncated = !eos,
                };
            }
            const embed = try net.encodePatches(&step, patch);
            h = try net.advance(&g, &lm, &res, embed, embed, null);
        }
        return error.NoAudio;
    }
};

fn multiHan(s: []const u8) bool {
    if (s.len < 6 or s.len % 3 != 0) return false;
    var i: usize = 0;
    while (i < s.len) : (i += 3) {
        if (s[i] < 0xe4 or s[i] > 0xe9) return false;
        const cp = std.unicode.utf8Decode(s[i..][0..3]) catch return false;
        if (cp < 0x4e00 or cp > 0x9fff) return false;
    }
    return true;
}

test "voxcpm2: the reference mask excludes both markers and the final prompt token" {
    const ids = [_]u32{ 11, 12 };
    const with_ref = try Prompt.make(&ids, 2);
    try std.testing.expectEqualSlices(u32, &.{ 103, 0, 0, 104, 11, 12, 101 }, with_ref.tokens[0..with_ref.len]);
    try std.testing.expectEqualSlices(bool, &.{ false, true, true, false, false, false, false }, with_ref.flags[0..with_ref.len]);
    const plain = try Prompt.make(&ids, 0);
    try std.testing.expectEqualSlices(u32, &.{ 11, 12, 101 }, plain.tokens[0..plain.len]);
    try std.testing.expectEqualSlices(bool, &.{ false, false, false }, plain.flags[0..plain.len]);
    try std.testing.expectError(error.PromptTooLong, Prompt.make(&ids, 1020));
}
