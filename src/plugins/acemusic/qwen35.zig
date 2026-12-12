//! The Qwen3.5 layer stack ACE-Music-V1-Flash builds three of its four networks from (the DiT backbone, its two text
//! towers, and the looped language model): mlx-lm's `qwen3_5` DecoderLayer (gated GQA attention with q/k norms and
//! partial RoPE every fourth layer, Gated DeltaNet everywhere else, SwiGLU MLP), with the reference DiT's `Tower`
//! numerics: every RMS norm in f32 with the `1 + w` offset and rounded once (`_rms`), and the GDN as the reference
//! `_gdn` writes it (L2-normalized q/k in the activation dtype, the recurrence in f32 on mlx-lm's kernel, the gated
//! norm in f32).
//!
//! The DiT runs it bidirectionally: every odd-index GDN layer reads the sequence reversed (up to the last valid row),
//! and layers 18-23 add the "refiner" (16 learned key/value vectors attended from the audio rows, scaled) before the
//! residual. The text towers run it causally with 4-bit affine weights (`nn.quantize`, group 64).

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const resident = @import("../../sdk/weights/resident.zig");
const gdn_kernels = @import("../../sdk/blocks/gdn/kernels.zig");
const fused_rows = @import("../../sdk/blocks/linear/fused_rows.zig");
const w8a8 = @import("../../sdk/blocks/dit/w8a8.zig");
const activations = @import("../../sdk/blocks/mlp/fused_activations.zig");

const Graph = ops.Graph;
const Array = ops.Array;
const Dtype = ops.Dtype;

pub fn swiglu(g: *Graph, gate: Array, up: Array) !Array {
    if (try activations.fusedSwiGLU(g.s, gate, up)) |x| return g.adopt(x);
    return g.mul(try g.silu(gate), up);
}

/// Affine quantization group (the reference's `nn.quantize(group_size=64)`).
pub const GROUP: c_int = 64;

/// The layer geometry a `config.json` tower section names.
pub const Geometry = struct {
    hidden: c_int,
    layers: usize,
    heads: c_int,
    kv_heads: c_int,
    head_dim: c_int,
    rope_dims: c_int,
    rope_base: f32,
    k_heads: c_int,
    v_heads: c_int,
    dk: c_int,
    dv: c_int,
    conv_k: c_int,
    intermediate: c_int,
    eps: f32,
    interval: usize,

    pub fn isAttention(geo: Geometry, i: usize) bool {
        return (i + 1) % geo.interval == 0;
    }
    pub fn keyDim(geo: Geometry) c_int {
        return geo.k_heads * geo.dk;
    }
    pub fn valueDim(geo: Geometry) c_int {
        return geo.v_heads * geo.dv;
    }

    const Json = struct {
        hidden_size: u32,
        intermediate_size: u32,
        num_hidden_layers: u32,
        num_attention_heads: u32,
        num_key_value_heads: u32,
        head_dim: u32,
        linear_num_value_heads: u32,
        linear_num_key_heads: u32,
        linear_key_head_dim: u32,
        linear_value_head_dim: u32,
        linear_conv_kernel_dim: u32,
        rms_norm_eps: f64 = 1e-6,
        full_attention_interval: u32 = 4,
        partial_rotary_factor: ?f64 = null,
        rope_theta: ?f64 = null,
        rope_parameters: ?struct { rope_theta: f64 = 100000, partial_rotary_factor: f64 = 0.25 } = null,
        layer_types: ?[]const []const u8 = null,
    };

    /// mlx-lm's `TextModelArgs` reading: `rope_parameters` wins over the top-level rope fields, `layer_types` (when
    /// given) must agree with `full_attention_interval`.
    pub fn parse(a: std.mem.Allocator, v: std.json.Value) !Geometry {
        const j = std.json.parseFromValueLeaky(Json, a, v, .{ .ignore_unknown_fields = true }) catch return error.BadTowerConfig;
        const theta = if (j.rope_parameters) |r| r.rope_theta else j.rope_theta orelse 100000;
        const factor = if (j.rope_parameters) |r| r.partial_rotary_factor else j.partial_rotary_factor orelse 0.25;
        if (j.num_hidden_layers == 0 or j.full_attention_interval == 0 or j.num_key_value_heads == 0 or
            j.num_attention_heads % j.num_key_value_heads != 0 or j.linear_num_value_heads % j.linear_num_key_heads != 0)
            return error.BadTowerConfig;
        const geo: Geometry = .{
            .hidden = @intCast(j.hidden_size),
            .layers = j.num_hidden_layers,
            .heads = @intCast(j.num_attention_heads),
            .kv_heads = @intCast(j.num_key_value_heads),
            .head_dim = @intCast(j.head_dim),
            .rope_dims = @intFromFloat(@as(f64, @floatFromInt(j.head_dim)) * factor),
            .rope_base = @floatCast(theta),
            .k_heads = @intCast(j.linear_num_key_heads),
            .v_heads = @intCast(j.linear_num_value_heads),
            .dk = @intCast(j.linear_key_head_dim),
            .dv = @intCast(j.linear_value_head_dim),
            .conv_k = @intCast(j.linear_conv_kernel_dim),
            .intermediate = @intCast(j.intermediate_size),
            .eps = @floatCast(j.rms_norm_eps),
            .interval = j.full_attention_interval,
        };
        if (j.layer_types) |types| {
            if (types.len != geo.layers) return error.BadTowerConfig;
            for (types, 0..) |t, i| if (std.mem.eql(u8, t, "full_attention") != geo.isAttention(i)) return error.BadTowerConfig;
        }
        return geo;
    }
};

/// A bias-free linear: dense (x @ w^T), 4/8-bit affine (`quantized_matmul`) or the w8a8 route's int8 copy.
pub const Lin = struct {
    w: Array,
    scales: Array = .{},
    biases: Array = .{},
    bits: c_int = 0,
    /// Under `--w8a8` on NAX, the copy that replaces the dense `w` (owned by the `Owner`).
    w8: ?w8a8.Weight = null,

    pub fn apply(l: *const Lin, g: *Graph, x: Array) !Array {
        if (l.w8) |*q| return g.adopt(try w8a8.forward(x, q, g.s));
        if (l.bits != 0) return g.qmm(x, l.w, l.scales, l.biases, GROUP, l.bits);
        return g.matmul(x, try g.transpose(l.w, &.{ 1, 0 }));
    }
};

pub const Refiner = struct {
    /// [1, heads, 16, dim]
    key: Array,
    value: Array,
    /// f32 scalar
    scale: Array,
};

pub const Layer = struct {
    attention: bool,
    in_norm: Array,
    post_norm: Array,
    // attention
    q: Lin = undefined,
    k: Lin = undefined,
    v: Lin = undefined,
    o: Lin = undefined,
    q_norm: Array = .{},
    k_norm: Array = .{},
    // gated delta net
    qkv: Lin = undefined,
    z: Lin = undefined,
    a: Lin = undefined,
    b: Lin = undefined,
    out: Lin = undefined,
    conv_w: Array = .{},
    a_log: Array = .{},
    dt_bias: Array = .{},
    norm_w: Array = .{},
    // mlp
    gate: Lin,
    up: Lin,
    down: Lin,
    refiner: ?Refiner = null,
};

/// How a forward reads the sequence.
pub const Mode = union(enum) {
    /// Causal attention, every GDN layer forward (the text towers).
    causal,
    /// The DiT: an additive attention mask [1, 1, 1, L], the reverse index [L] (int32) the odd GDN layers read
    /// through, and the first audio row (the refiner reads rows `audio_start..`); `valid` [1, L - audio_start, 1]
    /// (bool) keeps the refiner off padding rows, null when every row is valid.
    bidi: struct { mask: Array, reverse: Array, audio_start: c_int, valid: ?Array = null },
};

/// Arrays a loader converted and keeps (evaluated once at load, freed together).
pub const Owner = struct {
    a: std.mem.Allocator,
    s: mlx.mlx_stream,
    owned: std.ArrayList(Array) = .empty,
    int8: std.ArrayList(w8a8.Weight) = .empty,

    pub fn deinit(o: *Owner) void {
        for (o.owned.items) |x| _ = mlx.mlx_array_free(x);
        o.owned.deinit(o.a);
        for (o.int8.items) |*q| q.deinit();
        o.int8.deinit(o.a);
    }

    pub fn adopt(o: *Owner, x: Array) !Array {
        errdefer _ = mlx.mlx_array_free(x);
        try mlx.check(mlx.mlx_array_eval(x));
        try o.owned.append(o.a, x);
        return x;
    }

    /// `x` cast to `dt` (and transposed by `perm` when given), evaluated and owned.
    pub fn convert(o: *Owner, x: Array, dt: Dtype, perm: ?[]const c_int) !Array {
        var c = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&c, x, dt, o.s));
        if (perm) |p| {
            defer _ = mlx.mlx_array_free(c);
            var tr = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_transpose_axes(&tr, c, p.ptr, p.len, o.s));
            defer _ = mlx.mlx_array_free(tr);
            var cont = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_contiguous(&cont, tr, false, o.s));
            return o.adopt(cont);
        }
        return o.adopt(c);
    }

    pub fn takeAs(o: *Owner, w: *resident.Weights, name: []const u8, dt: Dtype) !Array {
        const x = try take(w, name);
        defer _ = mlx.mlx_array_free(x);
        return o.convert(x, dt, null);
    }

    /// The `1 + w` RMS norm weight in f32 (the reference's `_rms`).
    pub fn normWeight(o: *Owner, w: *resident.Weights, name: []const u8) !Array {
        const x = try take(w, name);
        defer _ = mlx.mlx_array_free(x);
        var f = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&f, x, .float32, o.s));
        defer _ = mlx.mlx_array_free(f);
        const one = mlx.mlx_array_new_float(1);
        defer _ = mlx.mlx_array_free(one);
        var sum = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_add(&sum, f, one, o.s));
        return o.adopt(sum);
    }

    /// [16, heads * dim] -> [1, heads, 16, dim] (the per-head views the reference builds once).
    pub fn refinerTable(o: *Owner, w: *resident.Weights, name: []const u8, heads: c_int, dim: c_int) !Array {
        const x = try take(w, name);
        defer _ = mlx.mlx_array_free(x);
        if (ops.shape(x).len != 2 or ops.shape(x)[0] != 16 or ops.shape(x)[1] != heads * dim) return error.BadRefiner;
        var g = Graph.init(o.a, o.s);
        defer g.deinit();
        const r = try g.contiguous(try g.transpose(try g.reshape(try g.astype(x, .bfloat16), &.{ 1, 16, heads, dim }), &.{ 0, 2, 1, 3 }));
        return o.adopt(g.escape(r));
    }

    /// Quantized linears that read one input joined along their output rows: one matmul serves them all at a
    /// one-row input (each row's dot product is the same at any output width). Each part becomes a row view of the
    /// joined buffers, so no weight is held twice. Null when they are dense or their packing differs.
    pub fn join(o: *Owner, parts: []const *Lin) !?Lin {
        if (parts.len < 2 or parts.len > 4 or parts[0].bits == 0) return null;
        var ptrs: [4][3]*mlx.mlx_array = undefined;
        var old: [4][3]Array = undefined;
        for (parts, 0..) |p, i| {
            if (p.bits != parts[0].bits) return null;
            ptrs[i] = .{ &p.w, &p.scales, &p.biases };
            old[i] = .{ p.w, p.scales, p.biases };
        }
        const f = (try fused_rows.fuseRowGroup(ptrs[0..parts.len], o.s)) orelse return null;
        const joined: Lin = .{ .w = try o.adopt(f.w), .scales = try o.adopt(f.s), .biases = try o.adopt(f.b), .bits = parts[0].bits };
        for (parts, old[0..parts.len]) |p, orig| for ([3]Array{ p.w, p.scales, p.biases }, orig) |view, was| {
            try mlx.check(mlx.mlx_array_eval(view));
            for (o.owned.items) |*slot| if (slot.ctx == was.ctx) {
                _ = mlx.mlx_array_free(was);
                slot.* = view;
                break;
            };
        };
        return joined;
    }

    pub fn lin(o: *Owner, w: *resident.Weights, name: []const u8, bits: c_int) !Lin {
        const x = try take(w, name);
        defer _ = mlx.mlx_array_free(x);
        return o.quantizeLin(x, bits);
    }

    /// The dense linear `name` as its int8 copy where the w8a8 route runs and takes its shape, else bf16.
    pub fn int8Lin(o: *Owner, w: *resident.Weights, name: []const u8) !Lin {
        const x = try take(w, name);
        defer _ = mlx.mlx_array_free(x);
        const sh = ops.shape(x);
        if (!mlx.streamIsGpu(o.s) or sh.len != 2 or !w8a8.eligible(@intCast(sh[1]), @intCast(sh[0]))) return o.quantizeLin(x, 0);
        var q = try w8a8.Weight.fromDense(x, o.s);
        errdefer q.deinit();
        try o.int8.append(o.a, q);
        return .{ .w = .{}, .w8 = q };
    }

    /// `bits` 0 keeps bf16; so does a weight whose input width is not a whole number of groups (`nn.quantize`'s own
    /// predicate skips those).
    pub fn quantizeLin(o: *Owner, x: Array, bits: c_int) !Lin {
        const sh = ops.shape(x);
        if (bits == 0 or @mod(sh[sh.len - 1], GROUP) != 0) return .{ .w = try o.convert(x, .bfloat16, null) };
        var bf = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&bf, x, .bfloat16, o.s));
        defer _ = mlx.mlx_array_free(bf);
        var parts = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(parts);
        try mlx.check(mlx.mlx_quantize(&parts, bf, mlx.mlx_optional_int.some(GROUP), mlx.mlx_optional_int.some(bits), "affine", .{ .ctx = null }, o.s));
        if (mlx.mlx_vector_array_size(parts) != 3) return error.QuantizeFailed;
        var l: Lin = .{ .w = .{}, .bits = bits };
        inline for (.{ "w", "scales", "biases" }, 0..) |field, i| {
            var p = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_vector_array_get(&p, parts, i));
            @field(l, field) = try o.adopt(p);
        }
        return l;
    }
};

/// An embedding table, 4/8-bit affine like MLX's `QuantizedEmbedding` (only the looked-up rows are unpacked) or bf16.
pub const Embedding = struct {
    w: Array,
    scales: Array = .{},
    biases: Array = .{},
    bits: c_int = 0,

    pub fn load(own: *Owner, w: *resident.Weights, name: []const u8, bits: c_int) !Embedding {
        const l = try own.lin(w, name, bits);
        return .{ .w = l.w, .scales = l.scales, .biases = l.biases, .bits = l.bits };
    }

    /// ids [n] (int32 or uint32) -> [n, dim] in the table's dtype (bf16).
    pub fn lookup(e: *const Embedding, g: *Graph, ids: Array) !Array {
        if (e.bits == 0) return g.take(e.w, ids, 0);
        return g.call(mlx.mlx_dequantize, .{
            try g.take(e.w, ids, 0),
            try g.take(e.scales, ids, 0),
            try g.take(e.biases, ids, 0),
            mlx.mlx_optional_int.some(GROUP),
            mlx.mlx_optional_int.some(e.bits),
            "affine",
            Array{},
            mlx.mlx_optional_dtype.none(),
        });
    }

    /// The tied output head: x [.., dim] -> logits [.., vocab] (`as_linear`).
    pub fn asLinear(e: *const Embedding, g: *Graph, x: Array) !Array {
        return (Lin{ .w = e.w, .scales = e.scales, .biases = e.biases, .bits = e.bits }).apply(g, x);
    }
};

pub const Tower = struct {
    a: std.mem.Allocator,
    s: mlx.mlx_stream,
    geo: Geometry,
    layers: []Layer,
    final_norm: Array,
    /// Every array this tower holds.
    own: Owner,
    /// f32 ones [dv]: the weightless RMS norm of the GDN output.
    ones_dv: Array = .{},

    /// Takes `prefix ++ "layers.{i}."` tensors out of `w` (they are removed as they are converted), `norm_name` for the
    /// final norm. `bits` 0 keeps every linear in bf16; 4 or 8 quantizes them (conv, norms and gates stay bf16/f32);
    /// `int8` loads them as the w8a8 route's copies where it runs. `refiner` reads `refiner_{key,value,scale}` on the
    /// layers that carry them.
    pub fn load(a: std.mem.Allocator, w: *resident.Weights, geo: Geometry, comptime prefix: []const u8, norm_name: []const u8, bits: c_int, int8: bool, s: mlx.mlx_stream) !Tower {
        var t: Tower = .{ .a = a, .s = s, .geo = geo, .layers = try a.alloc(Layer, geo.layers), .final_norm = .{}, .own = .{ .a = a, .s = s } };
        errdefer t.deinit();
        t.final_norm = try t.own.normWeight(w, norm_name);
        var ones = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_ones(&ones, &[_]c_int{geo.dv}, 1, .float32, s));
        t.ones_dv = try t.own.adopt(ones);
        const Lins = struct {
            own: *Owner,
            w: *resident.Weights,
            bits: c_int,
            int8: bool,
            fn get(m: @This(), name: []const u8) !Lin {
                return if (m.int8) m.own.int8Lin(m.w, name) else m.own.lin(m.w, name, m.bits);
            }
        };
        const lins: Lins = .{ .own = &t.own, .w = w, .bits = bits, .int8 = int8 };
        var buf: [160]u8 = undefined;
        for (t.layers, 0..) |*l, i| {
            const lp = try std.fmt.bufPrint(&buf, prefix ++ "layers.{d}.", .{i});
            var nb: [192]u8 = undefined;
            const N = struct {
                fn n(b: []u8, p: []const u8, rest: []const u8) ![]const u8 {
                    return std.fmt.bufPrint(b, "{s}{s}", .{ p, rest });
                }
            };
            l.* = .{
                .attention = geo.isAttention(i),
                .in_norm = try t.own.normWeight(w, try N.n(&nb, lp, "input_layernorm.weight")),
                .post_norm = try t.own.normWeight(w, try N.n(&nb, lp, "post_attention_layernorm.weight")),
                .gate = try lins.get(try N.n(&nb, lp, "mlp.gate_proj.weight")),
                .up = try lins.get(try N.n(&nb, lp, "mlp.up_proj.weight")),
                .down = try lins.get(try N.n(&nb, lp, "mlp.down_proj.weight")),
            };
            if (l.attention) {
                l.q = try lins.get(try N.n(&nb, lp, "self_attn.q_proj.weight"));
                l.k = try lins.get(try N.n(&nb, lp, "self_attn.k_proj.weight"));
                l.v = try lins.get(try N.n(&nb, lp, "self_attn.v_proj.weight"));
                l.o = try lins.get(try N.n(&nb, lp, "self_attn.o_proj.weight"));
                l.q_norm = try t.own.normWeight(w, try N.n(&nb, lp, "self_attn.q_norm.weight"));
                l.k_norm = try t.own.normWeight(w, try N.n(&nb, lp, "self_attn.k_norm.weight"));
            } else {
                l.qkv = try lins.get(try N.n(&nb, lp, "linear_attn.in_proj_qkv.weight"));
                l.z = try lins.get(try N.n(&nb, lp, "linear_attn.in_proj_z.weight"));
                l.a = try lins.get(try N.n(&nb, lp, "linear_attn.in_proj_a.weight"));
                l.b = try lins.get(try N.n(&nb, lp, "linear_attn.in_proj_b.weight"));
                l.out = try lins.get(try N.n(&nb, lp, "linear_attn.out_proj.weight"));
                // PyTorch's depthwise Conv1d [C, 1, K] -> MLX's [C, K, 1].
                const conv = try take(w, try N.n(&nb, lp, "linear_attn.conv1d.weight"));
                defer _ = mlx.mlx_array_free(conv);
                l.conv_w = try t.own.convert(conv, .bfloat16, &.{ 0, 2, 1 });
                l.a_log = try t.own.takeAs(w, try N.n(&nb, lp, "linear_attn.A_log"), .float32);
                l.dt_bias = try t.own.takeAs(w, try N.n(&nb, lp, "linear_attn.dt_bias"), .bfloat16);
                l.norm_w = try t.own.takeAs(w, try N.n(&nb, lp, "linear_attn.norm.weight"), .bfloat16);
            }
            if (w.get(try N.n(&nb, lp, "refiner_key")) != null) {
                const heads = if (l.attention) geo.heads else geo.k_heads;
                const dim = @divExact(geo.hidden, heads);
                l.refiner = .{
                    .key = try t.own.refinerTable(w, try N.n(&nb, lp, "refiner_key"), heads, dim),
                    .value = try t.own.refinerTable(w, try N.n(&nb, lp, "refiner_value"), heads, dim),
                    .scale = try t.own.takeAs(w, try N.n(&nb, lp, "refiner_scale"), .float32),
                };
            }
        }
        return t;
    }

    pub fn deinit(t: *Tower) void {
        t.own.deinit();
        t.a.free(t.layers);
    }

    // ── forward ──

    /// x [1, L, hidden] -> the final-normed hidden state [1, L, hidden] (x's dtype).
    pub fn forward(t: *const Tower, parent: *Graph, x_in: Array, mode: Mode) !Array {
        var g = parent.scope();
        defer g.deinit();
        var x = x_in;
        for (t.layers, 0..) |*l, i| {
            var c = g.scope();
            defer c.deinit();
            const y = try t.layer(&c, l, i, x, mode);
            try ops.asyncMany(&.{y});
            if (i != 0) g.drop(x);
            x = try g.keep(y);
        }
        return parent.keep(try rmsOffset(&g, x, t.final_norm, t.geo.eps));
    }

    fn layer(t: *const Tower, parent: *Graph, l: *const Layer, i: usize, x: Array, mode: Mode) !Array {
        var g = parent.scope();
        defer g.deinit();
        const xn = try rmsOffset(&g, x, l.in_norm, t.geo.eps);
        var update: Array = undefined;
        var query: Array = .{};
        if (l.attention) {
            const mask: ops.Mask = switch (mode) {
                .causal => .causal,
                .bidi => |b| .{ .array = b.mask },
            };
            const r = try t.attention(&g, l, xn, mask);
            update = r[0];
            query = r[1];
        } else if (mode == .bidi and i % 2 == 1) {
            const rev = mode.bidi.reverse;
            const r = try t.gdn(&g, l, try g.take(xn, rev, 1));
            update = try g.take(r[0], rev, 1);
            if (l.refiner != null) query = try g.take(r[1], rev, 1);
        } else {
            const r = try t.gdn(&g, l, xn);
            update = r[0];
            query = r[1];
        }
        if (l.refiner) |ref| switch (mode) {
            .causal => return error.RefinerNeedsAudioStart,
            .bidi => |b| update = try applyRefiner(&g, update, query, ref, b.audio_start, b.valid),
        };
        const h = try g.add(x, update);
        const hn = try rmsOffset(&g, h, l.post_norm, t.geo.eps);
        const mlp = try l.down.apply(&g, try swiglu(&g, try l.gate.apply(&g, hn), try l.up.apply(&g, hn)));
        return parent.keep(try g.add(h, mlp));
    }

    /// mlx-lm's gated attention; also returns the normed, rotated query [1, L, heads, dim] (the refiner reads it).
    fn attention(t: *const Tower, g: *Graph, l: *const Layer, xn: Array, mask: ops.Mask) ![2]Array {
        const geo = t.geo;
        const b = ops.shape(xn)[0];
        const n = ops.shape(xn)[1];
        const hd = geo.head_dim;
        const qg = try g.reshape(try l.q.apply(g, xn), &.{ b, n, geo.heads, 2 * hd });
        const q = try g.sliceAxis(qg, 3, 0, hd);
        const gate = try g.reshape(try g.sliceAxis(qg, 3, hd, 2 * hd), &.{ b, n, geo.heads * hd });
        const k = try g.reshape(try l.k.apply(g, xn), &.{ b, n, geo.kv_heads, hd });
        const v = try g.reshape(try l.v.apply(g, xn), &.{ b, n, geo.kv_heads, hd });
        const perm = [_]c_int{ 0, 2, 1, 3 };
        const qr = try g.rope(try g.transpose(try rmsOffset(g, q, l.q_norm, geo.eps), &perm), geo.rope_dims, geo.rope_base, 0);
        const kr = try g.rope(try g.transpose(try rmsOffset(g, k, l.k_norm, geo.eps), &perm), geo.rope_dims, geo.rope_base, 0);
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        const o = try g.sdpa(qr, kr, try g.transpose(v, &perm), scale, mask);
        const merged = try g.reshape(try g.transpose(o, &perm), &.{ b, n, geo.heads * hd });
        const out = try l.o.apply(g, try g.mul(merged, try g.sigmoid(gate)));
        return .{ out, try g.transpose(qr, &perm) };
    }

    /// The reference `_gdn`; also returns the post-convolution query [1, L, k_heads, dk] before its L2 norm.
    fn gdn(t: *const Tower, g: *Graph, l: *const Layer, x: Array) ![2]Array {
        const geo = t.geo;
        const b = ops.shape(x)[0];
        const n = ops.shape(x)[1];
        const kd = geo.keyDim();
        const vd = geo.valueDim();
        const channels = 2 * kd + vd;
        const dt = ops.dtype(x);
        const qkv = try g.padAxis(try l.qkv.apply(g, x), 1, geo.conv_k - 1, 0);
        const conv = try g.silu(try g.conv1d(qkv, l.conv_w, 1, 0, 1, channels));
        const q = try g.reshape(try g.sliceAxis(conv, 2, 0, kd), &.{ b, n, geo.k_heads, geo.dk });
        const k = try g.reshape(try g.sliceAxis(conv, 2, kd, 2 * kd), &.{ b, n, geo.k_heads, geo.dk });
        const v = try g.reshape(try g.sliceAxis(conv, 2, 2 * kd, channels), &.{ b, n, geo.v_heads, geo.dv });
        const qn = try l2(g, q);
        const kn = try l2(g, k);
        const av = try g.astype(try l.a.apply(g, x), .float32);
        const beta = try g.astype(try g.sigmoid(try l.b.apply(g, x)), .float32);
        const zero = try g.scalar(0, .float32);
        const softplus = try g.call(mlx.mlx_logaddexp, .{ try g.add(av, l.dt_bias), zero });
        const decay = try g.exp(try g.mul(try g.neg(try g.exp(l.a_log)), softplus));
        const qs = try g.mulScalar(try g.astype(qn, .float32), 1.0 / @sqrt(@as(f32, @floatFromInt(geo.dk))));
        const state = try g.zeros(&.{ b, geo.v_heads, geo.dv, geo.dk }, .float32);
        const y = (try stockGdn(g, qs, try g.astype(kn, .float32), try g.astype(v, .float32), decay, beta, state))[0];
        // The reference rounds the recurrence to the activation dtype before the gated norm.
        const yf = try g.astype(try g.astype(y, dt), .float32);
        const normed = try g.mul(try g.astype(try g.rmsNorm(yf, t.ones_dv, geo.eps), dt), l.norm_w);
        const zg = try g.silu(try g.astype(try g.reshape(try l.z.apply(g, x), &.{ b, n, geo.v_heads, geo.dv }), .float32));
        const gated = try g.reshape(try g.astype(try g.mul(normed, zg), dt), &.{ b, n, vd });
        return .{ try l.out.apply(g, gated), q };
    }
};

/// The reference's `_rms`: rms_norm(x in f32, (1 + w) in f32) rounded back to x's dtype.
pub fn rmsOffset(g: *Graph, x: Array, w_f32: Array, eps: f32) !Array {
    return g.astype(try g.rmsNorm(try g.astype(x, .float32), w_f32, eps), ops.dtype(x));
}

/// q * rsqrt(sum(q * q) + 1e-6) over the last axis, in q's dtype.
fn l2(g: *Graph, q: Array) !Array {
    return g.mul(q, try g.rsqrt(try g.addScalar(try g.sum(try g.mul(q, q), -1, true), 1e-6)));
}

/// 16 learned vectors attended from the audio rows, scaled, added before the residual (`_apply_refiner`).
fn applyRefiner(g: *Graph, output: Array, query: Array, ref: Refiner, audio_start: c_int, valid: ?Array) !Array {
    const sh = ops.shape(query);
    const b = sh[0];
    const n = sh[1];
    const heads = sh[2];
    const dim = sh[3];
    const perm = [_]c_int{ 0, 2, 1, 3 };
    const q = try g.transpose(try g.sliceAxis(query, 1, audio_start, n), &perm);
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(dim)));
    const delta = try g.reshape(try g.transpose(try g.sdpa(q, ref.key, ref.value, scale, .none), &perm), &.{ b, n - audio_start, heads * dim });
    const audio = try g.sliceAxis(output, 1, audio_start, n);
    var refined = try g.add(audio, try g.astype(try g.mul(try g.astype(delta, .float32), ref.scale), ops.dtype(audio)));
    if (valid) |m| refined = try g.where(m, refined, audio);
    return g.concat(&.{ try g.sliceAxis(output, 1, 0, audio_start), refined }, 1);
}

/// mlx-lm's `gated_delta_kernel` (the stock route): q, k, v and beta in their own dtype (the kernel reads each
/// buffer as it is given; `InT` names q's), decay and the state in f32. Returns y [B, T, Hv, Dv] (bf16) and the new
/// state [B, Hv, Dv, Dk] (f32).
pub fn stockGdn(g: *Graph, q: Array, k: Array, v: Array, decay: Array, beta: Array, state: Array) ![2]Array {
    const qs = ops.shape(q);
    const vs = ops.shape(v);
    const b = qs[0];
    const n = qs[1];
    const hk = qs[2];
    const dk = qs[3];
    const hv = vs[2];
    const dv = vs[3];
    if (!mlx.streamIsGpu(g.s)) {
        // The same recurrence as MLX ops (f32 state), where no Metal kernel runs.
        const r = try gdn_kernels.gdnRecurOps(g.s, q, k, v, decay, beta, state, false, false, .bfloat16);
        return .{ try g.adopt(r.y), try g.adopt(r.state) };
    }
    const t_scalar = try g.adopt(mlx.mlx_array_new_int(n));
    const config = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(config);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &[_]c_int{ b, n, hv, dv }, 4, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &[_]c_int{ b, hv, dv, dk }, 4, .float32));
    try gdn_kernels.gdnSetGrid(config, .stock, dv, hv, b);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "InT", ops.dtype(q)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "StT", .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "OutT", .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "Dk", dk));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "Dv", dv));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "Hk", hk));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "Hv", hv));
    const inputs = [_]Array{ q, k, v, decay, beta, state, t_scalar };
    const in_vec = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, try gdn_kernels.getGdnKernel(false), in_vec, config, g.s));
    if (mlx.mlx_vector_array_size(outs) != 2) return error.MetalKernelBadOutputCount;
    var y = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&y, outs, 0));
    const y_out = try g.adopt(y);
    var st = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&st, outs, 1));
    return .{ y_out, try g.adopt(st) };
}

/// The tensor `name` out of `w` (removed from the map; the caller frees the returned handle).
pub fn take(w: *resident.Weights, name: []const u8) !Array {
    const x = w.get(name) orelse {
        std.log.err("acemusic: missing tensor {s}", .{name});
        return error.MissingTensor;
    };
    var r = mlx.mlx_array_new();
    _ = mlx.mlx_array_set(&r, x);
    w.remove(name);
    return r;
}

// ── tests ──

const testing = std.testing;

test "acemusic qwen35: the tower geometry reads mlx-lm's TextModelArgs fields" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const text =
        \\{"hidden_size": 2048, "intermediate_size": 6144, "num_hidden_layers": 24, "num_attention_heads": 8,
        \\ "num_key_value_heads": 2, "head_dim": 256, "linear_num_value_heads": 16, "linear_num_key_heads": 16,
        \\ "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4, "rms_norm_eps": 1e-06,
        \\ "rope_parameters": {"type": "default", "rope_theta": 10000000.0, "partial_rotary_factor": 0.25}}
    ;
    const v = try std.json.parseFromSliceLeaky(std.json.Value, a, text, .{});
    const geo = try Geometry.parse(a, v);
    try testing.expectEqual(@as(c_int, 64), geo.rope_dims);
    try testing.expectEqual(@as(f32, 1e7), geo.rope_base);
    try testing.expect(geo.isAttention(3) and geo.isAttention(23) and !geo.isAttention(18));
    try testing.expectEqual(@as(c_int, 6144), 2 * geo.keyDim() + geo.valueDim());
    const bad = try std.json.parseFromSliceLeaky(std.json.Value, a,
        \\{"hidden_size": 64, "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 2,
        \\ "num_key_value_heads": 1, "head_dim": 32, "linear_num_value_heads": 2, "linear_num_key_heads": 2,
        \\ "linear_key_head_dim": 32, "linear_value_head_dim": 32, "linear_conv_kernel_dim": 4,
        \\ "layer_types": ["full_attention", "linear_attention"]}
    , .{});
    try testing.expectError(error.BadTowerConfig, Geometry.parse(a, bad));
}

test "acemusic: SwiGLU matches the composed activation across verify rows" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var g = Graph.init(std.testing.allocator, s);
    defer g.deinit();
    const x = try g.reshape(try g.arange(-160, 160, 1, .float32), &.{ 1, 5, 64 });
    inline for (.{ .bfloat16, .float16, .float32 }) |dt| {
        const gate = try g.astype(try g.mulScalar(x, 0.05), dt);
        const up = try g.astype(x, dt);
        try ops.expectBitEqual(try swiglu(&g, gate, up), try g.mul(try g.silu(gate), up));
    }
}
