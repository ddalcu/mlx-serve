//! ACE-Music-V1-Flash's looped language model: the reference `acemusic/lm/flash_loop.py` on mlx-lm's stock `qwen3_5`
//! (the numerics are mlx-lm's, not the DiT's: bf16 RMS norms with the `1 + w` folded into a bf16 weight, q/k of the
//! GDN through `normalize_qk`, softplus in the activation dtype, `precise_swiglu` on the gated norm), 4-bit affine at
//! load like the reference's default `ACEMUSIC_WEIGHT_BITS` (`nn.quantize`, group 64: every linear and the tied
//! embedding).
//!
//! The 24 physical layers run as 32 visits for depth 2: layers 0-7, the core 8-15 `depth` times, then 16-23. Every
//! visit keeps its own cache. In front of each core visit, the loop boundary:
//!
//!   first visit:   write = (hidden @ P^T) * scale;  state = initial[position]
//!   later visits:  state = hidden
//!   retained = state * decay, minus its projection on `write` (orthogonal injection, in f32);  hidden = retained + write
//!
//! `initial` is the pack's `loop/initial_state.safetensors` when present, else MLX's normal draw under key 42 over the
//! 24576-position context, scaled by 1/sqrt(width), exactly as the reference builds it.
//!
//! The head is the tied (quantized) embedding table: the full vocabulary for the plan, or only the music tokens and
//! the stop tokens for the music stage (the reference's `set_head(allow=...)`).

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const resident = @import("../../sdk/weights/resident.zig");
const tok_mod = @import("../../sdk/tokenizer/tokenizer.zig");
const qwen35 = @import("qwen35.zig");
const gdn_decode = @import("../../sdk/blocks/gdn/decode.zig");
const gdn_fused = @import("../../sdk/blocks/gdn/decode_fused.zig");
const log = @import("../../sdk/util/log.zig");
const drafter_mod = @import("drafter.zig");

const Graph = ops.Graph;
const Array = ops.Array;
const Lin = qwen35.Lin;
const Owner = qwen35.Owner;

pub const CONTEXT: c_int = 24576;
/// The published pack's music vocabulary (`<|00000|>` .. `<|32767|>`); a pack's own is counted from its tokenizer.
pub const MUSIC_TOKENS = 32768;
/// Prompt tokens per prefill forward (bounds the activations on small machines).
pub const PREFILL_CHUNK: usize = 1024;
/// Draft tokens per round, the reference's `DRAFT_CAP` at one request; a round verifies one row more.
pub const DRAFT_PLAN: c_int = 7;
pub const DRAFT_MUSIC: c_int = 4;

const Layer = struct {
    attention: bool,
    /// bf16 (1 + w), mlx-lm's sanitized `nn.RMSNorm` weights
    in_norm: Array,
    post_norm: Array,
    q: Lin = undefined,
    k: Lin = undefined,
    v: Lin = undefined,
    o: Lin = undefined,
    q_norm: Array = .{},
    k_norm: Array = .{},
    qkv: Lin = undefined,
    z: Lin = undefined,
    a: Lin = undefined,
    b: Lin = undefined,
    out: Lin = undefined,
    conv_w: Array = .{},
    a_log: Array = .{},
    dt_bias: Array = .{},
    norm_w: Array = .{},
    gate: Lin,
    up: Lin,
    down: Lin,
    /// One decode row's projections as one matmul each (`Owner.join`): GDN [qkv | z | a | b] or attention
    /// [q | k | v], and the MLP's [gate | up]. Null on a dense load.
    joined: ?Lin = null,
    gate_up: ?Lin = null,
};

/// What the head scores.
pub const Head = enum {
    /// The whole vocabulary (the plan stage; the caller masks the music tokens).
    full,
    /// The music tokens then the stop tokens, in id order (`music_ids`).
    music,
};

pub const Lm = struct {
    a: std.mem.Allocator,
    s: mlx.mlx_stream,
    geo: qwen35.Geometry,
    vocab: usize,
    depth: usize,
    layers: []Layer,
    final_norm: Array,
    embed: qwen35.Embedding,
    /// The head's rows for the music stage: `music_ids` gathered out of the table.
    music_head: Lin,
    /// Sorted: the music tokens <|00000|>..<|32767|>, then the stop tokens.
    music_ids: []u32,
    /// `music_ids` on the device (u32): a music-head pick to its token without a read-back.
    music_ids_dev: Array,
    projection: Array,
    loop_scale: Array,
    loop_decay: Array,
    initial: Array,
    ortho_eps: ?f32,
    own: Owner,
    /// bf16 ones [dk]: `rms_norm(x, None)` of `normalize_qk`.
    ones_dk: Array = .{},
    /// The fused GDN step's q/k scales (0-d bf16: 1/dk, 1/sqrt(dk)) and its gated norm's eps (0-d f32).
    q_scale: Array = .{},
    k_scale: Array = .{},
    eps_arr: Array = .{},
    /// Decode rows take the joined projections and the fused GDN step (off: the composed chain, for parity tests).
    fused: bool = true,
    /// The stages sample on the host from read-back logits even on the GPU (for parity tests).
    host_sampling: bool = false,
    /// The pack's drafter (owned), when it has one and this LM can verify its drafts.
    drafter: ?*drafter_mod.Drafter = null,
    tok: tok_mod.Tokenizer,
    first_music: u32,
    /// Music tokens, contiguous from `first_music`.
    music_tokens: u32,
    /// The looped core: physical layers [core_start, core_end) (`loop/config.json` `layout`, prelude/core/coda).
    core_start: usize,
    core_end: usize,
    think_end: u32,
    end_of_text: u32,
    /// eos and <|im_end|> (`contract.stop_token_ids`)
    stops: [2]u32,

    /// `dir` is the pack's `lm/`; `bits` 4 or 8 quantizes (16: bf16); `depth` the core visits (1-3, the weights use 2).
    pub fn load(io: std.Io, a: std.mem.Allocator, dir: []const u8, bits: c_int, depth: usize, s: mlx.mlx_stream) !*Lm {
        if (depth < 1 or depth > 3) return error.BadLoopDepth;
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const ar = arena.allocator();
        const cfg_text = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(ar, &.{ dir, "config.json" }), ar, .limited(1 << 20));
        const cfg = std.json.parseFromSliceLeaky(std.json.Value, ar, cfg_text, .{}) catch return error.BadLmConfig;
        if (cfg != .object) return error.BadLmConfig;
        const text = cfg.object.get("text_config") orelse cfg;
        if (text != .object) return error.BadLmConfig;
        const geo = try qwen35.Geometry.parse(ar, text);
        if (text.object.get("tie_word_embeddings")) |t| if (t != .bool or !t.bool) return error.UntiedHead;
        const vocab_v = text.object.get("vocab_size") orelse return error.BadLmConfig;
        if (vocab_v != .integer or vocab_v.integer <= 0) return error.BadLmConfig;
        const q_bits: c_int = if (bits == 16) 0 else bits;

        const m = try a.create(Lm);
        errdefer a.destroy(m);
        m.* = undefined;
        m.a = a;
        m.s = s;
        m.geo = geo;
        m.vocab = @intCast(vocab_v.integer);
        m.depth = depth;
        m.fused = true;
        m.host_sampling = false;
        m.drafter = null;
        m.own = .{ .a = a, .s = s };
        errdefer m.own.deinit();
        m.layers = try a.alloc(Layer, geo.layers);
        errdefer a.free(m.layers);
        m.tok = try tok_mod.loadTokenizerAny(io, a, dir);
        errdefer m.tok.deinit();
        const eos: ?u32 = if (text.object.get("eos_token_id")) |e| (if (e == .integer and e.integer >= 0) @intCast(e.integer) else null) else null;
        try m.vocabulary(eos);
        errdefer a.free(m.music_ids);

        {
            var w = try resident.loadWeightsFile(a, dir, "model.safetensors");
            defer w.deinit();
            try m.loadLayers(&w, q_bits);
            m.final_norm = try m.stockNorm(&w, "model.language_model.norm.weight");
            m.embed = try qwen35.Embedding.load(&m.own, &w, "model.language_model.embed_tokens.weight", q_bits);
        }
        if (ops.shape(m.embed.w)[0] != @as(c_int, @intCast(m.vocab))) return error.BadLmWeights;
        m.music_head = try m.headRows(m.music_ids);
        m.music_ids_dev = try m.own.adopt(mlx.mlx_array_new_data(m.music_ids.ptr, &[_]c_int{@intCast(m.music_ids.len)}, 1, .uint32));
        try m.loadLoop(io, ar, dir);
        var ones = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_ones(&ones, &[_]c_int{geo.dk}, 1, .bfloat16, s));
        m.ones_dk = try m.own.adopt(ones);
        const inv = 1.0 / @as(f32, @floatFromInt(geo.dk));
        m.q_scale = try m.scalarBf16(inv);
        m.k_scale = try m.scalarBf16(@sqrt(inv));
        m.eps_arr = try m.own.adopt(mlx.mlx_array_new_float(geo.eps));
        return m;
    }

    pub fn deinit(m: *Lm) void {
        if (m.drafter) |d| d.deinit();
        m.tok.deinit();
        m.own.deinit();
        m.a.free(m.music_ids);
        m.a.free(m.layers);
        m.a.destroy(m);
    }

    /// The music-token range, the stop tokens and the stage markers, checked the way `contract.validate_music_tokenizer`
    /// and `cot_stop_token_ids` check them.
    fn vocabulary(m: *Lm, eos: ?u32) !void {
        const first = m.idOf("<|00000|>") orelse return error.NoMusicTokens;
        // Contiguous `<|NNNNN|>` from the first.
        var count: u32 = 1;
        while (count < 100000) : (count += 1) {
            var buf: [16]u8 = undefined;
            const name = try std.fmt.bufPrint(&buf, "<|{d:0>5}|>", .{count});
            const id = m.idOf(name) orelse break;
            if (id != first + count) return error.NoMusicTokens;
        }
        if (count < 2) return error.NoMusicTokens;
        m.first_music = first;
        m.music_tokens = count;
        m.think_end = m.idOf("</think>") orelse return error.NoThinkMarker;
        m.end_of_text = m.idOf("<|endoftext|>") orelse return error.NoEndOfText;
        const im_end = m.idOf("<|im_end|>") orelse return error.NoImEnd;
        m.stops = .{ eos orelse im_end, im_end };
        var ids: std.ArrayList(u32) = .empty;
        errdefer ids.deinit(m.a);
        try ids.ensureTotalCapacity(m.a, count + 2);
        for (0..count) |i| ids.appendAssumeCapacity(first + @as(u32, @intCast(i)));
        for (m.stops) |stop| if (std.mem.indexOfScalar(u32, ids.items, stop) == null) ids.appendAssumeCapacity(stop);
        std.mem.sort(u32, ids.items, {}, std.sort.asc(u32));
        m.music_ids = try ids.toOwnedSlice(m.a);
    }

    /// A token's id: an added token (the music tokens, the stage markers) or a vocabulary entry.
    pub fn idOf(m: *const Lm, name: []const u8) ?u32 {
        return m.tok.specialTokenId(name) orelse m.tok.vocab.get(name);
    }

    pub fn isStop(m: *const Lm, id: u32) bool {
        return id == m.stops[0] or id == m.stops[1];
    }

    fn scalarBf16(m: *Lm, v: f32) !Array {
        var g = Graph.init(m.a, m.s);
        defer g.deinit();
        return m.own.adopt(g.escape(try g.scalar(v, .bfloat16)));
    }

    /// bf16(w + 1): mlx-lm's `sanitize` on a bf16 checkpoint.
    fn stockNorm(m: *Lm, w: *resident.Weights, name: []const u8) !Array {
        const x = try qwen35.take(w, name);
        defer _ = mlx.mlx_array_free(x);
        var g = Graph.init(m.a, m.s);
        defer g.deinit();
        return m.own.adopt(g.escape(try g.addScalar(try g.astype(x, .bfloat16), 1.0)));
    }

    fn loadLayers(m: *Lm, w: *resident.Weights, bits: c_int) !void {
        const own = &m.own;
        var buf: [192]u8 = undefined;
        for (m.layers, 0..) |*l, i| {
            const name = struct {
                fn f(b: []u8, index: usize, rest: []const u8) ![]const u8 {
                    return std.fmt.bufPrint(b, "model.language_model.layers.{d}.{s}", .{ index, rest });
                }
            }.f;
            l.* = .{
                .attention = m.geo.isAttention(i),
                .in_norm = try m.stockNorm(w, try name(&buf, i, "input_layernorm.weight")),
                .post_norm = try m.stockNorm(w, try name(&buf, i, "post_attention_layernorm.weight")),
                .gate = try own.lin(w, try name(&buf, i, "mlp.gate_proj.weight"), bits),
                .up = try own.lin(w, try name(&buf, i, "mlp.up_proj.weight"), bits),
                .down = try own.lin(w, try name(&buf, i, "mlp.down_proj.weight"), bits),
            };
            if (l.attention) {
                l.q = try own.lin(w, try name(&buf, i, "self_attn.q_proj.weight"), bits);
                l.k = try own.lin(w, try name(&buf, i, "self_attn.k_proj.weight"), bits);
                l.v = try own.lin(w, try name(&buf, i, "self_attn.v_proj.weight"), bits);
                l.o = try own.lin(w, try name(&buf, i, "self_attn.o_proj.weight"), bits);
                l.q_norm = try m.stockNorm(w, try name(&buf, i, "self_attn.q_norm.weight"));
                l.k_norm = try m.stockNorm(w, try name(&buf, i, "self_attn.k_norm.weight"));
            } else {
                l.qkv = try own.lin(w, try name(&buf, i, "linear_attn.in_proj_qkv.weight"), bits);
                l.z = try own.lin(w, try name(&buf, i, "linear_attn.in_proj_z.weight"), bits);
                l.a = try own.lin(w, try name(&buf, i, "linear_attn.in_proj_a.weight"), bits);
                l.b = try own.lin(w, try name(&buf, i, "linear_attn.in_proj_b.weight"), bits);
                l.out = try own.lin(w, try name(&buf, i, "linear_attn.out_proj.weight"), bits);
                const conv = try qwen35.take(w, try name(&buf, i, "linear_attn.conv1d.weight"));
                defer _ = mlx.mlx_array_free(conv);
                l.conv_w = try own.convert(conv, .bfloat16, &.{ 0, 2, 1 });
                // bf16 as the checkpoint ships it: the fused step reads it at the activation width.
                l.a_log = try own.takeAs(w, try name(&buf, i, "linear_attn.A_log"), .bfloat16);
                l.dt_bias = try own.takeAs(w, try name(&buf, i, "linear_attn.dt_bias"), .bfloat16);
                l.norm_w = try own.takeAs(w, try name(&buf, i, "linear_attn.norm.weight"), .bfloat16);
            }
            l.joined = if (l.attention) try own.join(&.{ &l.q, &l.k, &l.v }) else try own.join(&.{ &l.qkv, &l.z, &l.a, &l.b });
            l.gate_up = try own.join(&.{ &l.gate, &l.up });
        }
    }

    /// The table's rows `ids` as a head (quantization is per row, so rows gather cleanly).
    fn headRows(m: *Lm, ids: []const u32) !Lin {
        var g = Graph.init(m.a, m.s);
        defer g.deinit();
        const index = try g.fromSlice(u32, ids, &.{@intCast(ids.len)});
        var l: Lin = .{ .w = try m.own.adopt(g.escape(try g.contiguous(try g.take(m.embed.w, index, 0)))), .bits = m.embed.bits };
        if (l.bits != 0) {
            l.scales = try m.own.adopt(g.escape(try g.contiguous(try g.take(m.embed.scales, index, 0))));
            l.biases = try m.own.adopt(g.escape(try g.contiguous(try g.take(m.embed.biases, index, 0))));
        }
        return l;
    }

    fn loadLoop(m: *Lm, io: std.Io, ar: std.mem.Allocator, dir: []const u8) !void {
        const loop_dir = try std.fs.path.join(ar, &.{ dir, "loop" });
        m.ortho_eps = null;
        // The published layout, prelude 8 / core 8 / coda 8, when the config names none.
        m.core_start = 8;
        m.core_end = 16;
        if (std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(ar, &.{ loop_dir, "config.json" }), ar, .limited(1 << 16))) |text| {
            const Cfg = struct { injection: ?[]const u8 = null, ortho_eps: f64 = 1e-6, layout: ?[3]u32 = null };
            const c = std.json.parseFromSliceLeaky(Cfg, ar, text, .{ .ignore_unknown_fields = true }) catch return error.BadLoopConfig;
            if (c.injection) |inj| if (std.mem.eql(u8, inj, "orthoinj")) {
                m.ortho_eps = @floatCast(c.ortho_eps);
            };
            if (c.layout) |l| {
                if (l[1] == 0 or @as(usize, l[0]) + l[1] + l[2] != m.layers.len) return error.BadLoopConfig;
                m.core_start = l[0];
                m.core_end = l[0] + l[1];
            }
        } else |_| {}
        if (m.core_end > m.layers.len) return error.BadLoopConfig;
        const width = m.geo.hidden;
        var w = try resident.loadWeightsFile(m.a, loop_dir, "weights.safetensors");
        defer w.deinit();
        var g = Graph.init(m.a, m.s);
        defer g.deinit();
        const proj = try qwen35.take(&w, "projection.weight");
        defer _ = mlx.mlx_array_free(proj);
        m.projection = try m.own.adopt(g.escape(try g.contiguous(try g.transpose(try g.astype(proj, .bfloat16), &.{ 1, 0 }))));
        const dt = try qwen35.take(&w, "dt_bias");
        defer _ = mlx.mlx_array_free(dt);
        const log_a = try qwen35.take(&w, "log_a");
        defer _ = mlx.mlx_array_free(log_a);
        // step = softplus(dt_bias) in f32; scale = bf16(step); decay = bf16(exp(-step * exp(log_a))).
        const dt_step = try g.call(mlx.mlx_logaddexp, .{ try g.astype(dt, .float32), try g.scalar(0, .float32) });
        m.loop_scale = try m.own.adopt(g.escape(try g.astype(dt_step, .bfloat16)));
        m.loop_decay = try m.own.adopt(g.escape(try g.astype(try g.exp(try g.mul(try g.neg(dt_step), try g.exp(try g.astype(log_a, .float32)))), .bfloat16)));
        // The initial-state table: the pack's, else the reference's seeded draw (the published pack ships none). Looked
        // for first: a failed MLX load aborts.
        const table_path = try std.fs.path.join(ar, &.{ loop_dir, "initial_state.safetensors" });
        if (std.Io.Dir.cwd().access(io, table_path, .{})) |_| {
            var tw = try resident.loadWeightsFile(m.a, loop_dir, "initial_state.safetensors");
            defer tw.deinit();
            const t = try qwen35.take(&tw, "initial_state");
            defer _ = mlx.mlx_array_free(t);
            m.initial = try m.own.adopt(g.escape(try g.astype(t, .bfloat16)));
        } else |_| {
            var key = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_random_key(&key, 42));
            const k = try g.adopt(key);
            const draw = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ CONTEXT, width }, 2, mlx.mlx_dtype.bfloat16, 0, 1, k });
            m.initial = try m.own.adopt(g.escape(try g.div(draw, try g.scalar(@sqrt(@as(f32, @floatFromInt(width))), .bfloat16))));
        }
        const sh = ops.shape(m.initial);
        if (sh.len != 2 or sh[0] < CONTEXT or sh[1] != width) return error.BadLoopWeights;
    }

    /// The visit list: physical layer index per logical visit.
    fn visits(m: *const Lm, out: []usize) []usize {
        var n: usize = 0;
        for (0..m.core_start) |i| {
            out[n] = i;
            n += 1;
        }
        for (0..m.depth) |_| for (m.core_start..m.core_end) |i| {
            out[n] = i;
            n += 1;
        };
        for (m.core_end..m.layers.len) |i| {
            out[n] = i;
            n += 1;
        }
        return out[0..n];
    }

    pub fn visitCount(m: *const Lm) usize {
        return m.layers.len + (m.depth - 1) * (m.core_end - m.core_start);
    }

    // ── decoding ──

    /// One decode's caches: per visit the K/V buffers (attention) or the conv window and the recurrent state (GDN).
    pub const Session = struct {
        lm: *const Lm,
        caches: []Cache,
        eval_inputs: std.ArrayList(Array) = .empty,
        /// Tokens the caches hold.
        pos: c_int = 0,
        /// K/V rows allocated.
        cap: c_int,

        /// A verify's GDN visits also keep the rows' conv input [1, 3 + n, C] and states [n, 1, Hv, Dv, Dk] for `commit`.
        const Cache = struct { k: Array = .{}, v: Array = .{}, conv: Array = .{}, state: Array = .{}, conv_input: Array = .{}, state_seq: Array = .{} };
        const fields = .{ "k", "v", "conv", "state", "conv_input", "state_seq" };

        pub fn deinit(sess: *Session) void {
            for (sess.caches) |c| inline for (fields) |f| {
                if (@field(c, f).ctx != null) _ = mlx.mlx_array_free(@field(c, f));
            };
            sess.lm.a.free(sess.caches);
            sess.eval_inputs.deinit(sess.lm.a);
        }

        /// Evaluates `extra` together with every cache (the GDN conv windows are no input of the logits);
        /// `background` hands them to the GPU without the wait.
        pub fn evalWith(sess: *Session, extra: []const Array, ctx: ?*const drafter_mod.Drafter.Context, background: bool) !void {
            const list = &sess.eval_inputs;
            list.clearRetainingCapacity();
            try list.appendSlice(sess.lm.a, extra);
            if (ctx) |dr| try dr.arrays(list, sess.lm.a);
            for (sess.caches) |c| inline for (fields) |f| {
                if (@field(c, f).ctx != null) try list.append(sess.lm.a, @field(c, f));
            };
            if (background) try ops.asyncMany(list.items) else try ops.evalMany(list.items);
        }

        fn replace(slot: *Array, x: Array) void {
            if (slot.ctx != null) _ = mlx.mlx_array_free(slot.*);
            slot.* = x;
        }

        /// Keeps the first `kept` rows of the last verify (`Out.capture`): the K/V rows past them are dropped by
        /// position, each GDN visit takes its state after row `kept - 1`.
        pub fn commit(sess: *Session, rows: c_int, kept: c_int) !void {
            if (kept < 1 or kept > rows) return error.BadCommit;
            var g = Graph.init(sess.lm.a, sess.lm.s);
            defer g.deinit();
            const geo = sess.lm.geo;
            const keep_rows = geo.conv_k - 1;
            for (sess.caches) |*c| {
                if (c.conv_input.ctx == null) continue;
                if (kept < rows) {
                    replace(&c.conv, g.escape(try g.contiguous(try g.sliceAxis(c.conv_input, 1, kept, kept + keep_rows))));
                    const st = try g.sliceAxis(c.state_seq, 0, kept - 1, kept);
                    replace(&c.state, g.escape(try g.contiguous(try g.reshape(st, &.{ 1, geo.v_heads, geo.dv, geo.dk }))));
                }
                replace(&c.conv_input, .{});
                replace(&c.state_seq, .{});
            }
            sess.pos -= rows - kept;
        }
    };

    /// A session that can hold `capacity` tokens (at most the context).
    pub fn session(m: *const Lm, capacity: usize) !Session {
        if (capacity > CONTEXT) return error.ContextFull;
        const caches = try m.a.alloc(Session.Cache, m.visitCount());
        @memset(caches, .{});
        return .{ .lm = m, .caches = caches, .cap = @intCast(capacity) };
    }

    /// Feeds `ids` (prefill in chunks, or one decode token) and returns the last row's logits in f32 over the head's
    /// rows (caller frees).
    pub fn feed(m: *const Lm, sess: *Session, ids: []const u32, head: Head) ![]f32 {
        const logits = try m.feedLazy(sess, ids, head);
        defer _ = mlx.mlx_array_free(logits);
        try sess.evalWith(&.{logits}, null, false);
        const data = mlx.mlx_array_data_float32(logits) orelse return error.NoData;
        return try m.a.dupe(f32, data[0..@intCast(ops.shape(logits)[0])]);
    }

    /// `feed` without the last evaluation: the earlier prompt chunks run, the last one's logits [V] f32 come back
    /// unevaluated (caller frees) with the session's caches behind them.
    pub fn feedLazy(m: *const Lm, sess: *Session, ids: []const u32, head: Head) !Array {
        if (ids.len == 0) return error.EmptyInput;
        if (sess.pos + @as(c_int, @intCast(ids.len)) > sess.cap) return error.ContextFull;
        var start: usize = 0;
        while (true) {
            const end = @min(ids.len, start + PREFILL_CHUNK);
            var g = Graph.init(m.a, m.s);
            defer g.deinit();
            const index = try g.fromSlice(u32, ids[start..end], &.{@intCast(end - start)});
            if (end == ids.len) return (try m.step(sess, index, head)).?;
            _ = try m.step(sess, index, null);
            try sess.evalWith(&.{}, null, false);
            start = end;
        }
    }

    /// The token a head row `pick` ([1] int32 on the device) stands for, as the next step's input (caller frees).
    pub fn tokenOf(m: *const Lm, pick: Array, head: Head) !Array {
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        switch (head) {
            .full => try mlx.check(mlx.mlx_array_set(&out, pick)),
            .music => try mlx.check(mlx.mlx_take_axis(&out, m.music_ids_dev, pick, 0, m.s)),
        }
        return out;
    }

    /// Appends the tokens `ids` ([n] u32 or i32, a GPU array the caller may not have evaluated) to the session
    /// without evaluating anything: the last row's logits over `head` as f32 [V] (caller frees), null without a
    /// head.
    pub fn step(m: *const Lm, sess: *Session, ids: Array, head: ?Head) !?Array {
        return (try m.forward(sess, ids, head, .{})).logits;
    }

    /// What a forward returns besides the last row's logits.
    pub const Out = struct {
        /// Every row's logits [n, V].
        all_rows: bool = false,
        /// The outputs of these logical visits joined on the last axis, [1, n, visits * hidden] (the drafter's taps).
        taps: []const usize = &.{},
        /// The rows are a verify: each GDN visit keeps every row's state for `Session.commit`.
        capture: bool = false,
    };

    pub const Result = struct { logits: ?Array = null, taps: ?Array = null };

    /// `step` with `Out`'s extras (caller frees both).
    pub fn forward(m: *const Lm, sess: *Session, ids: Array, head: ?Head, o: Out) !Result {
        var g = Graph.init(m.a, m.s);
        defer g.deinit();
        const n: c_int = ops.shape(ids)[0];
        if (sess.pos + n > sess.cap) return error.ContextFull;
        var tapped: [8]Array = undefined;
        if (o.taps.len > tapped.len) return error.TooManyTaps;
        var x = try g.expandDims(try m.embed.lookup(&g, ids), 0);
        var order_buf: [64]usize = undefined;
        const order = m.visits(&order_buf);
        var write: Array = .{};
        var core_visit: usize = 0;
        for (order, 0..) |phys, v| {
            if (phys == m.core_start) {
                x = try m.boundary(&g, x, &write, core_visit == 0, sess.pos);
                core_visit += 1;
            }
            x = try m.layer(&g, &m.layers[phys], &sess.caches[v], x, sess, o.capture);
            for (o.taps, 0..) |t, i| if (t == v) {
                tapped[i] = x;
            };
        }
        sess.pos += n;
        var r: Result = .{};
        errdefer if (r.taps) |t| {
            _ = mlx.mlx_array_free(t);
        };
        if (o.taps.len > 0) r.taps = g.escape(try g.concat(tapped[0..o.taps.len], 2));
        const final = try g.rmsNorm(if (o.all_rows) x else try g.sliceAxis(x, 1, n - 1, n), m.final_norm, m.geo.eps);
        const logits = switch (head orelse return r) {
            .full => try m.embed.asLinear(&g, final),
            .music => try m.music_head.apply(&g, final),
        };
        const flat = try g.astype(try g.reshape(logits, if (o.all_rows) &.{ n, -1 } else &.{-1}), .float32);
        r.logits = g.escape(try g.contiguous(flat));
        return r;
    }

    /// The reference `Boundary` in front of a core visit.
    fn boundary(m: *const Lm, g: *Graph, hidden: Array, write: *Array, first: bool, pos: c_int) !Array {
        const n = ops.shape(hidden)[1];
        var state = hidden;
        if (first) {
            write.* = try g.mul(try g.matmul(hidden, m.projection), m.loop_scale);
            if (pos + n > ops.shape(m.initial)[0]) return error.ContextFull;
            state = try g.expandDims(try g.sliceAxis(m.initial, 0, pos, pos + n), 0);
        }
        var retained = try g.mul(state, m.loop_decay);
        if (m.ortho_eps) |eps| {
            const value = try g.astype(retained, .float32);
            const anchor = try g.astype(write.*, .float32);
            const coefficient = try g.div(try g.sum(try g.mul(value, anchor), -1, true), try g.addScalar(try g.sum(try g.mul(anchor, anchor), -1, true), eps));
            retained = try g.astype(try g.sub(value, try g.mul(coefficient, anchor)), ops.dtype(retained));
        }
        return g.add(retained, write.*);
    }

    fn layer(m: *const Lm, parent: *Graph, l: *const Layer, c: *Session.Cache, x: Array, sess: *Session, capture: bool) !Array {
        var g = parent.scope();
        defer g.deinit();
        const eps = m.geo.eps;
        const xn = try g.rmsNorm(x, l.in_norm, eps);
        const r = if (l.attention) try m.attention(&g, l, c, xn, sess) else try m.gdn(&g, l, c, xn, capture);
        const h = try g.add(x, r);
        const hn = try g.rmsNorm(h, l.post_norm, eps);
        // At these widths both halves and the joined projection use the same NAX 4-bit reduction.
        const n = ops.shape(hn)[1];
        const verify = capture and n >= 4 and n <= 8 and l.gate.bits == 4 and
            m.geo.hidden == 2048 and ops.shape(l.gate.w)[0] == 6144 and @import("../../mlx/device.zig").naxAvailable();
        const act = if (m.fused and l.gate_up != null and (n == 1 or verify))
            try joinedSwiGLU(&g, l.gate_up.?, hn)
        else
            try qwen35.swiglu(&g, try l.gate.apply(&g, hn), try l.up.apply(&g, hn));
        const mlp = try l.down.apply(&g, act);
        return parent.keep(try g.add(h, mlp));
    }

    /// mlx-lm's `Qwen3NextAttention` over the visit's K/V buffers.
    fn attention(m: *const Lm, g: *Graph, l: *const Layer, c: *Session.Cache, xn: Array, sess: *Session) !Array {
        const geo = m.geo;
        const n = ops.shape(xn)[1];
        const hd = geo.head_dim;
        const pos = sess.pos;
        var p: [3]Array = undefined;
        if (m.decodeRow(xn, l.joined)) |j| {
            _ = try split(g, j, xn, &.{ 2 * geo.heads * hd, geo.kv_heads * hd, geo.kv_heads * hd }, &p);
        } else p = .{ try l.q.apply(g, xn), try l.k.apply(g, xn), try l.v.apply(g, xn) };
        const qg = try g.reshape(p[0], &.{ 1, n, geo.heads, 2 * hd });
        const q = try g.sliceAxis(qg, 3, 0, hd);
        const gate = try g.reshape(try g.sliceAxis(qg, 3, hd, 2 * hd), &.{ 1, n, geo.heads * hd });
        const perm = [_]c_int{ 0, 2, 1, 3 };
        const k = try g.transpose(try g.rmsNorm(try g.reshape(p[1], &.{ 1, n, geo.kv_heads, hd }), l.k_norm, geo.eps), &perm);
        const v = try g.transpose(try g.reshape(p[2], &.{ 1, n, geo.kv_heads, hd }), &perm);
        const qr = try g.rope(try g.transpose(try g.rmsNorm(q, l.q_norm, geo.eps), &perm), geo.rope_dims, geo.rope_base, pos);
        const kr = try g.rope(k, geo.rope_dims, geo.rope_base, pos);
        if (c.k.ctx == null) {
            var zk = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_zeros(&zk, &[_]c_int{ 1, geo.kv_heads, sess.cap, hd }, 4, .bfloat16, m.s));
            c.k = zk;
            var zv = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_zeros(&zv, &[_]c_int{ 1, geo.kv_heads, sess.cap, hd }, 4, .bfloat16, m.s));
            c.v = zv;
        }
        // Written in place: the session's old handle is released before the evaluation, so MLX can donate the buffer.
        const lo = [_]c_int{ 0, 0, pos, 0 };
        const hi = [_]c_int{ 1, geo.kv_heads, pos + n, hd };
        const k_all = try g.sliceUpdate(c.k, try g.astype(kr, .bfloat16), &lo, &hi);
        const v_all = try g.sliceUpdate(c.v, try g.astype(v, .bfloat16), &lo, &hi);
        Session.replace(&c.k, g.escape(k_all));
        Session.replace(&c.v, g.escape(v_all));
        const keys = try g.sliceAxis(k_all, 2, 0, pos + n);
        const values = try g.sliceAxis(v_all, 2, 0, pos + n);
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        const o = try g.sdpa(qr, keys, values, scale, if (n > 1) .causal else .none);
        const merged = try g.reshape(try g.transpose(o, &perm), &.{ 1, n, geo.heads * hd });
        return l.o.apply(g, try g.mul(merged, try g.sigmoid(gate)));
    }

    /// mlx-lm's `qwen3_5.GatedDeltaNet` with its cache.
    fn gdn(m: *const Lm, g: *Graph, l: *const Layer, c: *Session.Cache, x: Array, capture: bool) !Array {
        const geo = m.geo;
        const n = ops.shape(x)[1];
        const kd = geo.keyDim();
        const vd = geo.valueDim();
        const channels = 2 * kd + vd;
        const keep_rows = geo.conv_k - 1;
        var p: [4]Array = undefined;
        var all: ?Array = null;
        if (m.decodeRow(x, l.joined)) |j| {
            all = try split(g, j, x, &.{ channels, vd, geo.v_heads, geo.v_heads }, &p);
        } else p = .{ try l.qkv.apply(g, x), try l.z.apply(g, x), try l.a.apply(g, x), try l.b.apply(g, x) };
        const qkv = p[0];
        const av = p[2];
        const bv = p[3];
        if (capture) return m.gdnVerify(g, l, c, p);
        if (n == 1 and c.conv.ctx != null and c.state.ctx != null) if (try m.gdnStep(g, l, c, p, all)) |out| return out;
        const conv_state = if (c.conv.ctx != null) c.conv else try g.zeros(&.{ 1, keep_rows, channels }, ops.dtype(x));
        const conv_input = try g.concat(&.{ conv_state, qkv }, 1);
        const total = ops.shape(conv_input)[1];
        Session.replace(&c.conv, g.escape(try g.contiguous(try g.sliceAxis(conv_input, 1, total - keep_rows, total))));
        const conv = try g.silu(try g.conv1d(conv_input, l.conv_w, 1, 0, 1, channels));
        const q = try g.reshape(try g.sliceAxis(conv, 2, 0, kd), &.{ 1, n, geo.k_heads, geo.dk });
        const k = try g.reshape(try g.sliceAxis(conv, 2, kd, 2 * kd), &.{ 1, n, geo.k_heads, geo.dk });
        const v = try g.reshape(try g.sliceAxis(conv, 2, 2 * kd, channels), &.{ 1, n, geo.v_heads, geo.dv });
        // normalize_qk: q * inv^2 and k * inv after a weightless RMS norm whose eps is the L2 eps scaled by inv^2.
        const inv: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(geo.dk)));
        const rms_eps = 1e-6 * inv * inv;
        const qn = try g.mulScalar(try g.rmsNorm(q, m.ones_dk, rms_eps), inv * inv);
        const kn = try g.mulScalar(try g.rmsNorm(k, m.ones_dk, rms_eps), inv);
        const beta = try g.sigmoid(bv);
        // compute_g: exp(-exp(A_log f32) * softplus(a + dt_bias)), softplus in the activation dtype.
        const softplus = try g.call(mlx.mlx_logaddexp, .{ try g.add(av, l.dt_bias), try g.scalarLike(av, 0) });
        const decay = try g.exp(try g.mul(try g.neg(try g.exp(try g.astype(l.a_log, .float32))), softplus));
        const state = if (c.state.ctx != null) c.state else try g.zeros(&.{ 1, geo.v_heads, geo.dv, geo.dk }, .float32);
        const r = try qwen35.stockGdn(g, qn, kn, v, decay, beta, state);
        Session.replace(&c.state, g.escape(r[1]));
        return m.gatedOut(g, l, r[0], p[1]);
    }

    /// One decode token: the prework and the recurrence in one dispatch (`gdn_decode.recur`), then the gated norm
    /// reading z out of the joined row. Null where the kernel declines (the caller runs the chain).
    fn gdnStep(m: *const Lm, g: *Graph, l: *const Layer, c: *Session.Cache, p: [4]Array, all: ?Array) !?Array {
        if (!m.fused or !gdn_fused.gdnDecodeRecurEnabled()) return null;
        const geo = m.geo;
        const r = (try gdn_decode.recur(.{ .hk = geo.k_heads, .hv = geo.v_heads, .dk = geo.dk, .dv = geo.dv }, .{
            .qkv = p[0],
            .z = p[1],
            .a = p[2],
            .b = p[3],
            .conv_state = c.conv,
            .ssm_state = c.state,
            .conv_w = l.conv_w,
            .A_log = l.a_log,
            .dt_bias = l.dt_bias,
            .q_scale = m.q_scale,
            .k_scale = m.k_scale,
            .norm_w = l.norm_w,
            .eps = m.eps_arr,
            .signs = .{ .ctx = null },
        }, m.s)) orelse return null;
        Session.replace(&c.conv, r.conv_state);
        Session.replace(&c.state, r.ssm_state);
        const y = try g.adopt(r.y);
        if (!gdn_fused.gdn_decode_recur_engaged) {
            gdn_fused.gdn_decode_recur_engaged = true;
            log.info("[acemusic] fused GDN decode engaged: Hk={d} Hv={d}\n", .{ geo.k_heads, geo.v_heads });
        }
        const vd = geo.valueDim();
        const z_src = all orelse p[1];
        const z_off: c_int = if (all != null) 2 * geo.keyDim() + vd else 0;
        const flat = (try gdn_fused.gdnNormGateFused(m.s, y, z_src, z_off, ops.shape(z_src)[2], l.norm_w, m.eps_arr, true, geo.v_heads, geo.dv, 1, 1)) orelse
            return try m.gatedOut(g, l, y, p[1]);
        return try l.out.apply(g, try g.adopt(flat));
    }

    /// Verify rows (at most `gdn_decode.FOLD_MAX_SEQ`): the decode kernel over the rows, every row's state kept, the
    /// gated norm folded in (`recurSeqFold`).
    fn gdnVerify(m: *const Lm, g: *Graph, l: *const Layer, c: *Session.Cache, p: [4]Array) !Array {
        const geo = m.geo;
        if (c.conv.ctx == null or c.state.ctx == null) return error.VerifyWithoutState;
        const n = ops.shape(p[0])[1];
        const f = (try gdn_decode.recurSeqFold(.{ .hk = geo.k_heads, .hv = geo.v_heads, .dk = geo.dk, .dv = geo.dv }, n, .{
            .qkv = p[0],
            .z = p[1],
            .a = p[2],
            .b = p[3],
            .conv_state = c.conv,
            .ssm_state = c.state,
            .conv_w = l.conv_w,
            .A_log = l.a_log,
            .dt_bias = l.dt_bias,
            .q_scale = m.q_scale,
            .k_scale = m.k_scale,
            .norm_w = l.norm_w,
            .eps = m.eps_arr,
            .signs = .{ .ctx = null },
        }, true, m.s)) orelse return error.VerifyDeclined;
        Session.replace(&c.conv, f.conv_state);
        Session.replace(&c.state, f.ssm_state);
        Session.replace(&c.conv_input, f.conv_input);
        Session.replace(&c.state_seq, f.state_seq);
        return l.out.apply(g, try g.adopt(f.gated));
    }

    /// Loads the drafter at `dir` (the pack's `drafter/`) at the LM's bits; a drafter this LM cannot verify is left out.
    pub fn attachDrafter(m: *Lm, io: std.Io, dir: []const u8, bits: c_int) !void {
        if (!try m.verifies()) return;
        m.drafter = try drafter_mod.Drafter.load(io, m.a, dir, bits, m.depth, m.visitCount(), m.music_ids, m.s);
        try m.drafter.?.shareTables(m.embed, m.music_head);
    }

    /// Whether this LM can verify draft rows (`gdnVerify`'s kernel: dk = dv = 128 on the GPU). Whether this GPU runs
    /// the kernel's threadgroup is known only once a width has been dispatched (`gdn_decode.foldDeclined`), so each
    /// verify width runs once on a scratch session.
    pub fn verifies(m: *const Lm) !bool {
        if (!mlx.streamIsGpu(m.s) or m.geo.dk != 128 or m.geo.dv != 128 or @rem(m.geo.v_heads, m.geo.k_heads) != 0) return false;
        const zeros: [DRAFT_PLAN + 1]u32 = @splat(0);
        for ([_]c_int{ DRAFT_PLAN + 1, DRAFT_MUSIC + 1 }) |rows| {
            var sess = try m.session(@intCast(rows + 1));
            defer sess.deinit();
            m.a.free(try m.feed(&sess, zeros[0..1], .full));
            var g = Graph.init(m.a, m.s);
            defer g.deinit();
            _ = m.forward(&sess, try g.fromSlice(u32, zeros[0..@intCast(rows)], &.{rows}), null, .{ .all_rows = true, .capture = true }) catch |e| switch (e) {
                error.VerifyDeclined => return false,
                else => return e,
            };
        }
        return true;
    }

    /// The attention and GDN projections include narrow outputs that change reduction at multiple rows.
    fn decodeRow(m: *const Lm, x: Array, joined: ?Lin) ?Lin {
        return if (m.fused and ops.shape(x)[1] == 1) joined else null;
    }

    /// RMSNormGated: rms_norm(y, w) then precise_swiglu(y, z, x) = bf16(silu(z f32) * x f32), then out_proj.
    fn gatedOut(m: *const Lm, g: *Graph, l: *const Layer, y: Array, z_flat: Array) !Array {
        const geo = m.geo;
        const n = ops.shape(y)[1];
        const z = try g.reshape(z_flat, &.{ 1, n, geo.v_heads, geo.dv });
        const normed = try g.rmsNorm(y, l.norm_w, geo.eps);
        const gated = try g.astype(try g.mul(try g.silu(try g.astype(z, .float32)), try g.astype(normed, .float32)), ops.dtype(y));
        return l.out.apply(g, try g.reshape(gated, &.{ 1, n, geo.valueDim() }));
    }
};

fn joinedSwiGLU(g: *Graph, joined: Lin, x: Array) !Array {
    const both = try joined.apply(g, x);
    if (try @import("../../sdk/blocks/mlp/fused_activations.zig").swigluJoined(g.s, both)) |y| return g.adopt(y);
    const half = @divExact(ops.shape(both)[2], 2);
    return qwen35.swiglu(g, try g.sliceAxis(both, 2, 0, half), try g.sliceAxis(both, 2, half, 2 * half));
}

/// `x` through a joined projection, cut back into parts of `widths` columns; returns the joined row.
fn split(g: *Graph, joined: Lin, x: Array, widths: []const c_int, out: []Array) !Array {
    const all = try joined.apply(g, x);
    var at: c_int = 0;
    for (widths, out) |w, *o| {
        o.* = try g.sliceAxis(all, 2, at, at + w);
        at += w;
    }
    return all;
}

// ── tests ──

const testing = std.testing;
const oracle = @import("oracle.zig");

// Env-gated oracle: ACEMUSIC_TEST_MODEL + ACEMUSIC_LM_*, fed by tests/dump_acemusic_fixtures.py.

test "acemusic lm oracle: the tokenizer and the last rows' full logits match the reference, prefill then decode" {
    const a = testing.allocator;
    const text = try oracle.bytes(a, .ACEMUSIC_LM_TEXT);
    defer a.free(text);
    const want_ids = try oracle.raw(i32, a, .ACEMUSIC_LM_IDS);
    defer a.free(want_ids);
    const want = try oracle.raw(f32, a, .ACEMUSIC_LM_LOGITS);
    defer a.free(want);
    const dir = try oracle.part(a, "lm");
    defer a.free(dir);
    const io = std.Io.Threaded.global_single_threaded.io();
    const m = try Lm.load(io, a, dir, 4, 2, mlx.mlx_default_gpu_stream_new());
    defer m.deinit();

    const ids = try m.tok.encode(a, text);
    defer a.free(ids);
    try testing.expectEqual(want_ids.len, ids.len);
    for (want_ids, ids) |w, g| try testing.expectEqual(@as(u32, @intCast(w)), g);

    // Row 0 ends the prefill; each later row is one decode step.
    const rows = want.len / m.vocab;
    try testing.expect(rows >= 2 and rows * m.vocab == want.len and rows < ids.len);
    var sess = try m.session(ids.len);
    defer sess.deinit();
    const cut = ids.len - rows + 1;
    for (0..rows) |r| {
        const got = try m.feed(&sess, if (r == 0) ids[0..cut] else ids[cut + r - 1 ..][0..1], .full);
        defer a.free(got);
        const ref = want[r * m.vocab ..][0..m.vocab];
        var label: [32]u8 = undefined;
        // bf16 logits over a 4-bit model: the scale wanders a percent or so while the direction holds.
        try oracle.expectClose(got, ref, 0.998, 0.03, try std.fmt.bufPrint(&label, "lm row {d}", .{r}));
        try testing.expectEqual(oracle.argmax(ref), oracle.argmax(got));
    }
}

test "acemusic lm: decode rows on the joined projections and the fused GDN step track the composed chain" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try @import("plugin.zig").stageKernelLmPack(arena.allocator(), &tmp);
    const m = try Lm.load(testing.io, a, try std.fs.path.join(arena.allocator(), &.{ root, "lm" }), 4, 2, mlx.gpuStream());
    defer m.deinit();
    var fused = try m.session(128);
    defer fused.deinit();
    var plain = try m.session(128);
    defer plain.deinit();
    var prompt: [40]u32 = undefined;
    for (&prompt, 0..) |*p, i| p.* = @intCast((i * 37 + 11) % 256);
    gdn_fused.gdn_decode_recur_engaged = false;
    var got = try m.feed(&fused, &prompt, .full);
    defer a.free(got);
    var want = try m.feed(&plain, &prompt, .full);
    defer a.free(want);
    for (0..64) |step_i| {
        var label: [32]u8 = undefined;
        try oracle.expectClose(got, want, 0.9995, 1e-2, try std.fmt.bufPrint(&label, "decode {d}", .{step_i}));
        // The greedy pick is the chain's, or a near tie on it (random layers put logits within an ulp or two).
        const id: u32 = @intCast(oracle.argmax(want));
        try testing.expect(want[oracle.argmax(got)] >= want[id] - 0.5);
        m.fused = true;
        const g2 = try m.feed(&fused, &.{id}, .full);
        a.free(got);
        got = g2;
        m.fused = false;
        const w2 = try m.feed(&plain, &.{id}, .full);
        a.free(want);
        want = w2;
    }
    m.fused = true;
    if (mlx.metalKernelsAvailable()) try testing.expect(gdn_fused.gdn_decode_recur_engaged);
}

test "acemusic lm: joined verify SwiGLU is bit exact at the pack widths" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    if (!@import("../../mlx/device.zig").naxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var g = Graph.init(testing.allocator, s);
    defer g.deinit();
    var owner: Owner = .{ .a = testing.allocator, .s = s };
    defer owner.deinit();
    const seq = try g.arange(0, 6144 * 2048, 1, .float32);
    const w = try g.reshape(try g.sin(seq), &.{ 6144, 2048 });
    var gate = try owner.quantizeLin(w, 4);
    var up = try owner.quantizeLin(try g.neg(w), 4);
    const joined = (try owner.join(&.{ &gate, &up })).?;
    for (4..9) |n| {
        const x = try g.astype(try g.reshape(try g.sliceAxis(w, 0, 0, @intCast(n)), &.{ 1, @intCast(n), 2048 }), .bfloat16);
        const want = try g.mul(try g.silu(try gate.apply(&g, x)), try up.apply(&g, x));
        try ops.expectBitEqual(try joinedSwiGLU(&g, joined, x), want);
    }
}
