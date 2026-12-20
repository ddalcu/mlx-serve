//! NemoChonk weight loading: raw Mistral consolidated (`layers.<sublayer>.*`, packed OCP MXFP4 per-expert banks,
//! mixed BF16 / OCP MXFP8 trunk) and adapted HF/MLX (`model.layers.<block>.*`, stacked `switch_mlp`) layouts.

const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const quant_abi = @import("../../abi/quant.zig");
const mlx = @import("../../mlx/ffi.zig");
const Scope = @import("../../mlx/scope.zig").Scope;
const params = @import("../../sdk/quant/params.zig");
const qmatmulProjected = @import("../../sdk/blocks/linear/qmatmul.zig").qmatmulProjected;
const takeContig = @import("../../mlx/array.zig").takeContig;
const transposeBf16Weight = @import("../../mlx/array.zig").transposeBf16Weight;
const log = @import("../../sdk/util/log.zig");
const config = @import("config.zig");
const Rank = @import("tp.zig").Rank;
const Cut = @import("../../sdk/bases/tp.zig").Cut;
const compact = @import("compact.zig");
const wide = @import("wide_residual.zig");

const gpa = std.heap.c_allocator;
const Array = mlx.mlx_array;
const QuantMode = params.QuantMode;

/// `WeightHooks.keep_key`: drop fake-quantizer and activation-scale tensors before they enter RAM.
/// Vision tensors are kept when `p.caps.images` is set; `mtp_*` tensors are kept when `p.spec.mtp_layout != .none`.
/// Always keeps `tok_embeddings.weight` and `mm_embeddings.tok_embeddings.weight`.
pub fn keepKey(p: *const abi.Parsed, key: abi.Str) callconv(.c) bool {
    const k = key.slice();
    if (std.mem.indexOf(u8, k, ".image_tokens_fake_quantizer") != null) return false;
    if (std.mem.endsWith(u8, k, ".qscale_act")) return false;
    if (p.spec.mtp_layout == .none) inline for (.{ "mtp_", "mtp.", "language_model.mtp." }) |head| {
        if (std.mem.startsWith(u8, k, head)) return false;
    };
    if (!p.caps.images) {
        inline for (.{
            "vision_encoder.",
            "pre_mm_projector_norm.",
            "patch_merger.",
            "vision_language_adapter.",
            "mm_embeddings.vision_encoder.",
            "mm_embeddings.patch_merger.",
            "mm_embeddings.pre_mm_projector_norm.",
            "mm_embeddings.vision_language_projection.",
            "vision_tower.",
            "multi_modal_projector.",
        }) |prefix| {
            if (std.mem.startsWith(u8, k, prefix)) return false;
        }
    }
    return true;
}

/// One trunk linear projection: either dense pre-transposed `[in, out]` (`s.ctx == null`) or MLX quantized `[out, packed]`.
pub const Linear = struct {
    w: Array = .{},
    s: Array = .{},
    b: Array = .{},
    bits: u32 = 0,
    group_size: u32 = 0,
    mode: QuantMode = .affine,

    pub fn deinit(self: *Linear) void {
        inline for (.{ self.w, self.s, self.b }) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        self.* = .{};
    }

    /// Tensor output projections are dense. Read BF16 weights in place on Metal and round only after the sum.
    pub fn partial(self: *const Linear, sc: *Scope, x: Array, f32_parts: bool) !Array {
        if (!f32_parts or mlx.mlx_array_dtype(self.w) == .float32) return self.forward(sc, x);
        const sh = mlx.getShape(x);
        const rows = try sc.reshape(try sc.astype(x, .float32), &.{ -1, sh[2] });
        const y = try @import("kernels.zig").lmHeadBf16F32(sc, rows, try sc.transpose(self.w, &.{ 1, 0 }));
        return sc.reshape(y, &.{ sh[0], sh[1], -1 });
    }

    const PadTest = @import("proof_test.zig").PadTest;

    fn padsOneRow(shape: []const c_int, s: mlx.mlx_stream) bool {
        if (shape.len < 2) return false;
        for (shape[0 .. shape.len - 1]) |d| if (d != 1) return false;
        return @import("kernels.zig").useMetal(s) or (@import("builtin").is_test and PadTest.emulate_metal);
    }

    /// `x @ W^T` (output kept in `sc`).
    pub fn forward(self: *const Linear, sc: *Scope, x: Array) !Array {
        if (self.s.ctx != null) {
            const sh = mlx.getShape(x);
            const solo = self.bits == 8 and self.group_size == 64 and soloLatent(device.device(), sh, mlx.getShape(self.w)[0]);
            return sc.keep(try qmatmulProjected(x, self.w, self.s, self.b, self.bits, self.group_size, self.mode, solo, sc.s));
        }
        const w_dt = mlx.mlx_array_dtype(self.w);
        const x_in = if (mlx.mlx_array_dtype(x) == w_dt) x else try sc.astype(x, w_dt);
        const shape = mlx.getShape(x_in);
        if (!padsOneRow(shape, sc.s)) return sc.matmul(x_in, self.w);

        // Metal's two-row matmul beats GEMV here, with a different reduction order.
        const axis = shape.len - 2;
        const rows = try sc.padAxis(x_in, @intCast(axis), 0, 1);
        const y = try sc.matmul(rows, self.w);
        if (@import("builtin").is_test) PadTest.products += @intFromBool(mlx.getShape(y)[axis] == 2);
        return sc.slice(y, axis, 0, 1);
    }
};

/// Fuse projections of one input into one and free the originals: quantized parts sharing (bits, group, mode)
/// concatenate their rows; dense same-dtype `[in, out_i]` NT views become one row-major `[sum(out_i), in]` buffer
/// wrapped in a zero-copy `[in, sum(out_i)]` NT view (preserving Steel-GEMM NT layout for T=4 verify).
/// Returns `null` (leaving `parts` untouched) when the parts do not share a layout.
pub fn tryFuseLinears(s: mlx.mlx_stream, parts: []const *Linear) !?Linear {
    if (parts.len == 0) return null;
    if (parts[0].s.ctx != null) return fuseQuantized(s, parts);
    const dt = if (parts[0].w.ctx != null and parts[0].s.ctx == null) mlx.mlx_array_dtype(parts[0].w) else return null;
    for (parts[1..]) |p| {
        if (p.w.ctx == null or p.s.ctx != null or mlx.mlx_array_dtype(p.w) != dt) return null;
    }
    var sc = Scope.init(gpa, s);
    defer sc.deinit();
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    for (parts) |p| {
        const row_major = try sc.transpose(p.w, &.{ 1, 0 });
        _ = mlx.mlx_vector_array_append_value(vec, row_major);
    }
    var stacked = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(stacked);
    try mlx.check(mlx.mlx_concatenate_axis(&stacked, vec, 0, s));
    try mlx.check(mlx.mlx_array_eval(stacked));
    const fused_nt = try transposeBf16Weight(stacked, s);
    errdefer _ = mlx.mlx_array_free(fused_nt);
    try mlx.check(mlx.mlx_array_eval(fused_nt));
    for (parts) |p| p.deinit();
    return .{ .w = fused_nt };
}

fn fuseQuantized(s: mlx.mlx_stream, parts: []const *Linear) !?Linear {
    const p0 = parts[0];
    const cols = mlx.getShape(p0.w)[1];
    for (parts[1..]) |p| {
        if (p.s.ctx == null or p.bits != p0.bits or p.group_size != p0.group_size or p.mode != p0.mode or
            (p.b.ctx == null) != (p0.b.ctx == null) or mlx.getShape(p.w)[1] != cols) return null;
    }
    var out: Linear = .{ .bits = p0.bits, .group_size = p0.group_size, .mode = p0.mode };
    errdefer out.deinit();
    inline for (.{ "w", "s", "b" }) |f| if (@field(p0.*, f).ctx != null) {
        const vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec);
        for (parts) |p| _ = mlx.mlx_vector_array_append_value(vec, @field(p.*, f));
        @field(out, f) = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_concatenate_axis(&@field(out, f), vec, 0, s));
        try mlx.check(mlx.mlx_array_eval(@field(out, f)));
    };
    for (parts) |p| p.deinit();
    return out;
}

/// Stacked 3D routed expert bank `[E, out, packed]` (quantized) or `[E, in, out]` (dense pre-transposed).
pub const ExpertBank = struct {
    w: Array = .{},
    s: Array = .{},
    b: Array = .{},
    bits: u32 = 0,
    group_size: u32 = 0,
    mode: QuantMode = .affine,

    pub fn deinit(self: *ExpertBank) void {
        inline for (.{ self.w, self.s, self.b }) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        self.* = .{};
    }
};

pub const GdpWeights = struct {
    /// Fused `[wq | wk | wv | wo_gate | w_decay | w_beta]` when all 6 share a layout, `[wq | wk | wv | wo_gate]` on an
    /// oQ pack (then `decay_beta` holds the rest); else empty.
    in_proj: Linear = .{},
    /// oQ's `[w_decay | w_beta]`, stored apart from its quantized `in_proj`.
    decay_beta: Linear = .{},
    wq: Linear = .{},
    wk: Linear = .{},
    wv: Linear = .{},
    wo_gate: Linear = .{},
    wo: Linear = .{},
    w_decay: Linear = .{},
    w_beta: Linear = .{},
    /// Concatenated `[q_conv1d, k_conv1d, v_conv1d]` reshaped to `[conv_dim, W, 1]`, f32 for FP32 conv accumulation.
    conv_w_f32: Array = .{},
    /// Precomputed `exp(A_log)` `[H_v]` f32.
    exp_a: Array = .{},
    /// `dt_bias` `[H_v]` f32.
    dt_bias: Array = .{},
    /// `o_norm.weight` reshaped `[1, 1, H_v, D_v]`, f32.
    o_norm_f32: Array = .{},

    pub fn deinit(self: *GdpWeights) void {
        self.in_proj.deinit();
        self.decay_beta.deinit();
        self.wq.deinit();
        self.wk.deinit();
        self.wv.deinit();
        self.wo_gate.deinit();
        self.wo.deinit();
        self.w_decay.deinit();
        self.w_beta.deinit();
        inline for (.{ self.conv_w_f32, self.exp_a, self.dt_bias, self.o_norm_f32 }) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
    }
};

pub const IndexerWeights = struct {
    q_input_norm_w: Array = .{},
    q_input_norm_b: Array = .{},
    wq_b: Linear = .{},
    wk: Linear = .{},
    k_norm_w: Array = .{},
    k_norm_b: Array = .{},
    weights_proj: Linear = .{},

    pub fn deinit(self: *IndexerWeights) void {
        self.wq_b.deinit();
        self.wk.deinit();
        self.weights_proj.deinit();
        inline for (.{ self.q_input_norm_w, self.q_input_norm_b, self.k_norm_w, self.k_norm_b }) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
    }
};

pub const DsaWeights = struct {
    /// Fused `[wq | wk | wv | (ix.wk | ix.weights_proj)]` when dense same-dtype; else empty.
    qkv_proj: Linear = .{},
    qkv_includes_idx: bool = false,
    wq: Linear = .{},
    wk: Linear = .{},
    wv: Linear = .{},
    wo: Linear = .{},
    indexer: ?IndexerWeights = null,

    pub fn deinit(self: *DsaWeights) void {
        self.qkv_proj.deinit();
        self.wq.deinit();
        self.wk.deinit();
        self.wv.deinit();
        self.wo.deinit();
        if (self.indexer) |*ix| ix.deinit();
    }
};

/// Fuse DSA input projections reading raw `x` into `dw.qkv_proj` (all 5 including indexer `wk`/`weights_proj`
/// when present and dense same-dtype, else 3 `[wq | wk | wv]`).
pub fn fuseDsaInputs(dw: *DsaWeights, s: mlx.mlx_stream) !void {
    if (dw.indexer) |*ix| {
        if (try tryFuseLinears(s, &.{ &dw.wq, &dw.wk, &dw.wv, &ix.wk, &ix.weights_proj })) |f5| {
            dw.qkv_proj = f5;
            dw.qkv_includes_idx = true;
            return;
        }
    }
    if (try tryFuseLinears(s, &.{ &dw.wq, &dw.wk, &dw.wv })) |f3| {
        dw.qkv_proj = f3;
        dw.qkv_includes_idx = false;
    }
}

pub const DenseFfnWeights = struct {
    w1: Linear = .{},
    w2: Linear = .{},

    pub fn deinit(self: *DenseFfnWeights) void {
        self.w1.deinit();
        self.w2.deinit();
    }
};

pub const MoeWeights = struct {
    shortcut_read: wide.Readout = .{},
    shortcut_norm: Array = .{},
    /// Router weight `[H, E]` f32 (pre-transposed for FP32 compute).
    gate_f32_t: Array = .{},
    /// Router bias `[E]` f32 (optional if `!use_load_balancing_bias`).
    router_biases: Array = .{},
    down_proj: Linear = .{},
    expert_norm: Array = .{},
    up_proj: Linear = .{},
    shared: ?DenseFfnWeights = null,
    w1: ExpertBank = .{},
    w2: ExpertBank = .{},
    /// The routed banks in compact form: `w1`/`w2` then keep their layout and hold no arrays.
    compact: ?compact.Bank = null,

    pub fn deinit(self: *MoeWeights) void {
        self.shortcut_read.deinit();
        inline for (.{ self.shortcut_norm, self.gate_f32_t, self.router_biases, self.expert_norm }) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        self.down_proj.deinit();
        self.up_proj.deinit();
        if (self.shared) |*sh| sh.deinit();
        self.w1.deinit();
        self.w2.deinit();
        if (self.compact) |*cb| cb.deinit();
    }
};

pub const MixerWeights = union(config.MixerKind) {
    gdp: GdpWeights,
    dsa: DsaWeights,

    pub fn deinit(self: *MixerWeights) void {
        switch (self.*) {
            .gdp => |*g| g.deinit(),
            .dsa => |*d| d.deinit(),
        }
    }
};

pub const FfnWeights = union(config.FfnKind) {
    none: void,
    dense: DenseFfnWeights,
    moe: MoeWeights,

    pub fn deinit(self: *FfnWeights) void {
        switch (self.*) {
            .none => {},
            .dense => |*d| d.deinit(),
            .moe => |*m| m.deinit(),
        }
    }
};

pub const BlockWeights = struct {
    attn_conn: wide.Connection = .{},
    attn_norm: Array = .{},
    mixer: MixerWeights = .{ .gdp = .{} },
    ffn_conn: wide.Connection = .{},
    ffn_norm: Array = .{},
    ffn: FfnWeights = .none,

    pub fn deinit(self: *BlockWeights) void {
        self.attn_conn.deinit();
        if (self.attn_norm.ctx != null) _ = mlx.mlx_array_free(self.attn_norm);
        self.mixer.deinit();
        self.ffn_conn.deinit();
        if (self.ffn_norm.ctx != null) _ = mlx.mlx_array_free(self.ffn_norm);
        self.ffn.deinit();
    }
};

pub const TrunkWeights = struct {
    /// Kept in stored `[V, H]` layout (dense or MLX quantized) for `take_axis` embedding lookup.
    embed: Linear = .{},
    blocks: []BlockWeights = &.{},
    final_read: wide.Readout = .{},
    final_norm: Array = .{},
    /// Kept in stored `[V, H]` layout (dense or MLX quantized); `lm_head_t` holds `[H, V]` for dense matmul.
    lm_head: Linear = .{},
    lm_head_tied: bool = false,
    /// Activation dtype inferred from `embed_tokens` / `norm.weight` (bf16 on real packs, f32 on synthetic tests).
    act_dtype: mlx.mlx_dtype = .bfloat16,
    /// Bytes this load holds fewer than the pack's shards: what compaction dropped.
    shed: usize = 0,

    pub fn deinit(self: *TrunkWeights) void {
        self.embed.deinit();
        for (self.blocks) |*b| b.deinit();
        if (self.blocks.len > 0) gpa.free(self.blocks);
        self.final_read.deinit();
        if (self.final_norm.ctx != null) _ = mlx.mlx_array_free(self.final_norm);
        if (!self.lm_head_tied) self.lm_head.deinit();
        self.* = .{};
    }
};

pub const Reader = struct {
    src: *const quant_abi.Source,
    cfg: *const config.Config,
    s: mlx.mlx_stream,
    model_qp: params.QuantParams,
    rank: Rank = .{},

    pub fn init(src: *const quant_abi.Source, cfg: *const config.Config, s: mlx.mlx_stream) Reader {
        return .{
            .src = src,
            .cfg = cfg,
            .s = s,
            .model_qp = .{
                .bits = cfg.quant.bits,
                .group_size = if (cfg.quant.group_size > 0) cfg.quant.group_size else 64,
                .mode = switch (cfg.quant.mode) {
                    .nvfp4 => .nvfp4,
                    .mxfp4 => .mxfp4,
                    .mxfp8 => .mxfp8,
                    else => .affine,
                },
            },
        };
    }

    pub fn raw(self: *const Reader, name: []const u8) Array {
        return .{ .ctx = self.src.tensor(name).ctx };
    }

    pub fn has(self: *const Reader, name: []const u8) bool {
        return self.raw(name).ctx != null;
    }

    pub fn share(self: *const Reader, name: []const u8) !Array {
        const a = self.raw(name);
        if (a.ctx == null) return error.MissingWeight;
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_array_set(&out, a));
        // A lazy CPU read queued behind the first collective can deadlock the GPU stream.
        if (self.rank.active()) try mlx.check(mlx.mlx_array_eval(out));
        return out;
    }

    pub fn shareF32(self: *const Reader, name: []const u8) !Array {
        const a = self.raw(name);
        if (a.ctx == null) return error.MissingWeight;
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        if (mlx.mlx_array_dtype(a) == .float32) {
            try mlx.check(mlx.mlx_array_set(&out, a));
            if (self.rank.active()) try mlx.check(mlx.mlx_array_eval(out));
        } else {
            try mlx.check(mlx.mlx_astype(&out, a, .float32, self.s));
            try mlx.check(mlx.mlx_array_eval(out));
        }
        return out;
    }

    /// Resolve first existing key among candidate layer prefixes (`layers.<m>`, `layers.<f>`, `model.layers.<b>`, ...).
    pub fn findKey(self: *const Reader, buf: []u8, prefixes: []const []const u8, leaf: []const u8) ![]const u8 {
        for (prefixes) |p| {
            const k = try std.fmt.bufPrint(buf, "{s}.{s}", .{ p, leaf });
            if (self.has(k)) return k;
        }
        return error.MissingWeight;
    }

    /// The first of `leaves` (each layout's name for one tensor) the pack carries under `prefixes`.
    pub fn findKeyOf(self: *const Reader, buf: []u8, prefixes: []const []const u8, comptime leaves: []const []const u8) ![]const u8 {
        inline for (leaves) |leaf| if (self.findKey(buf, prefixes, leaf)) |k| return k else |_| {};
        return error.MissingWeight;
    }

    /// `loadLinearAny` over each layout's name for one projection.
    pub fn loadLinearOf(self: *const Reader, prefixes: []const []const u8, comptime leaves: []const []const u8, in_dim: u32) !Linear {
        var bb: [256]u8 = undefined;
        inline for (leaves) |leaf| if (self.findBase(&bb, prefixes, leaf)) |base| return self.loadLinear(base, in_dim) else |_| {};
        return error.MissingWeight;
    }

    pub fn findBase(self: *const Reader, buf: []u8, prefixes: []const []const u8, leaf_base: []const u8) ![]const u8 {
        var kb: [320]u8 = undefined;
        for (prefixes) |p| {
            const wkey = try std.fmt.bufPrint(&kb, "{s}.{s}.weight", .{ p, leaf_base });
            if (self.has(wkey)) return try std.fmt.bufPrint(buf, "{s}.{s}", .{ p, leaf_base });
        }
        return error.MissingWeight;
    }

    /// Convert FP32 power-of-two scale or E8M0 uint8 scale into E8M0 uint8.
    fn toE8m0(self: *const Reader, sc: Array) !Array {
        if (mlx.mlx_array_dtype(sc) == .uint8) {
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_array_set(&out, sc));
            return out;
        }
        var sc_scope = Scope.init(gpa, self.s);
        defer sc_scope.deinit();
        const f32_sc = if (mlx.mlx_array_dtype(sc) == .float32) sc else try sc_scope.astype(sc, .float32);
        var contig = mlx.mlx_array_new();
        const c_arr = try sc_scope.res(mlx.mlx_contiguous(&contig, f32_sc, false, self.s), &contig);
        var u32_raw = mlx.mlx_array_new();
        const bits = try sc_scope.res(mlx.mlx_view(&u32_raw, c_arr, .uint32, self.s), &u32_raw);
        const s23: u32 = 23;
        const shift = try sc_scope.keep(mlx.mlx_array_new_data(&s23, &[_]c_int{}, 0, .uint32));
        var shifted_raw = mlx.mlx_array_new();
        const shifted = try sc_scope.res(mlx.mlx_right_shift(&shifted_raw, bits, shift, self.s), &shifted_raw);
        const mff: u32 = 0xFF;
        const mask = try sc_scope.keep(mlx.mlx_array_new_data(&mff, &[_]c_int{}, 0, .uint32));
        var masked_raw = mlx.mlx_array_new();
        const masked = try sc_scope.res(mlx.mlx_bitwise_and(&masked_raw, shifted, mask, self.s), &masked_raw);
        const u8_sc = try sc_scope.astype(masked, .uint8);
        try mlx.check(mlx.mlx_array_eval(u8_sc));
        return sc_scope.out(u8_sc);
    }

    /// Zero-copy `uint8 -> uint32` view (making contiguous first if needed) for OCP MXFP4/MXFP8 weights.
    fn viewU8AsU32(self: *const Reader, w_u8: Array) !Array {
        var sc = Scope.init(gpa, self.s);
        defer sc.deinit();
        var contig = mlx.mlx_array_new();
        const c_arr = try sc.res(mlx.mlx_contiguous(&contig, w_u8, false, self.s), &contig);
        var u32_raw = mlx.mlx_array_new();
        const w_u32 = try sc.res(mlx.mlx_view(&u32_raw, c_arr, .uint32, self.s), &u32_raw);
        try mlx.check(mlx.mlx_array_eval(w_u32));
        return sc.out(w_u32);
    }

    /// Load a linear projection `[out, in]` (quantized or dense pre-transposed `[in, out]`).
    pub fn loadLinear(self: *const Reader, base: []const u8, in_dim: u32) !Linear {
        return self.readLinear(base, in_dim, false);
    }

    fn readLinear(self: *const Reader, base: []const u8, in_dim: u32, comptime bank: bool) !Linear {
        var kb: [320]u8 = undefined;
        const w = self.raw(try std.fmt.bufPrint(&kb, "{s}.weight", .{base}));
        if (w.ctx == null) return error.MissingWeight;

        // 1. Standard MLX quantized triple (`scales` [+ `biases`]).
        const sc_mlx = self.raw(try std.fmt.bufPrint(&kb, "{s}.scales", .{base}));
        if (self.rank.active()) {
            if (mlx.getShape(w).len != (if (bank) 3 else 2)) return error.DistBadShape;
            if (!bank and (sc_mlx.ctx != null or mlx.mlx_array_dtype(w) == .uint8)) return error.DistQuantUnsupported;
        }
        if (sc_mlx.ctx != null) {
            const bi_mlx = self.raw(try std.fmt.bufPrint(&kb, "{s}.biases", .{base}));
            const w_use = if (mlx.mlx_array_dtype(w) == .uint8) try self.viewU8AsU32(w) else blk: {
                var r = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_array_set(&r, w));
                break :blk r;
            };
            errdefer _ = mlx.mlx_array_free(w_use);
            var sc_ref = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(sc_ref);
            try mlx.check(mlx.mlx_array_set(&sc_ref, sc_mlx));
            var bi_ref = mlx.mlx_array_new();
            errdefer if (bi_ref.ctx != null) {
                _ = mlx.mlx_array_free(bi_ref);
            };
            if (bi_mlx.ctx != null) try mlx.check(mlx.mlx_array_set(&bi_ref, bi_mlx));
            const qp = params.computeQuantParams(self.model_qp, w_use, sc_ref, if (in_dim > 0) in_dim else null);
            return .{ .w = w_use, .s = sc_ref, .b = bi_ref, .bits = qp.bits, .group_size = qp.group_size, .mode = qp.mode };
        }

        // 2. Raw Mistral OCP MXFP8 (`uint8` F8_E4M3 weight + `qscale_weight` / `weight_scale`).
        if (mlx.mlx_array_dtype(w) == .uint8) {
            const qsc = blk: {
                const a = self.raw(try std.fmt.bufPrint(&kb, "{s}.qscale_weight", .{base}));
                if (a.ctx != null) break :blk a;
                break :blk self.raw(try std.fmt.bufPrint(&kb, "{s}.weight_scale", .{base}));
            };
            if (qsc.ctx == null) return error.MissingWeightScale;
            const w_u32 = try self.viewU8AsU32(w);
            errdefer _ = mlx.mlx_array_free(w_u32);
            const sc_u8 = try self.toE8m0(qsc);
            return .{ .w = w_u32, .s = sc_u8, .bits = 8, .group_size = 32, .mode = .mxfp8 };
        }

        // 3. Dense BF16/FP16/FP32 weight (including real Nano layers with BF16 weight + FP32 qscale_weight).
        const wt = try transposeBf16Weight(w, self.s);
        errdefer _ = mlx.mlx_array_free(wt);
        try mlx.check(mlx.mlx_array_eval(wt));
        if (self.rank.active()) {
            try self.release(w);
            const scale = self.raw(try std.fmt.bufPrint(&kb, "{s}.qscale_weight", .{base}));
            if (scale.ctx != null) try self.release(scale);
        }
        return .{ .w = wt };
    }

    /// Load an embedding / untied head table kept in `[V, H]` layout (no transpose).
    fn loadTable(self: *const Reader, base: []const u8, in_dim: u32) !Linear {
        var kb: [320]u8 = undefined;
        const w = self.raw(try std.fmt.bufPrint(&kb, "{s}.weight", .{base}));
        if (w.ctx == null) return error.MissingWeight;
        const sc_mlx = self.raw(try std.fmt.bufPrint(&kb, "{s}.scales", .{base}));
        if (self.rank.active() and (sc_mlx.ctx != null or mlx.mlx_array_dtype(w) == .uint8)) return error.DistQuantUnsupported;
        if (sc_mlx.ctx != null) return self.loadLinear(base, in_dim);
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_array_set(&out, w));
        if (self.rank.active()) {
            try mlx.check(mlx.mlx_array_eval(out));
            try self.release(w);
        }
        return .{ .w = out };
    }

    pub fn loadLinearAny(self: *const Reader, prefixes: []const []const u8, leaf_base: []const u8, in_dim: u32) !Linear {
        var bb: [256]u8 = undefined;
        const base = try self.findBase(&bb, prefixes, leaf_base);
        return self.loadLinear(base, in_dim);
    }

    fn release(self: *const Reader, a: Array) !void {
        if (!self.src.releaseTensor(.{ .ctx = a.ctx })) return error.DistSourceReleaseFailed;
    }

    fn bounds(self: *const Reader, a: Array, axis: usize) ![2]c_int {
        const sh = mlx.getShape(a);
        if (axis >= sh.len or sh[axis] <= 0) return error.DistBadShape;
        const n: c_int = @intCast(self.rank.world_size);
        if (@mod(sh[axis], n) != 0) return error.DistShardUneven;
        const width = @divExact(sh[axis], n);
        const first = @as(c_int, @intCast(self.rank.rank)) * width;
        return .{ first, first + width };
    }

    // A strided take makes each gather copy the whole bank. Adding zero to force a copy can change signed zeros.
    fn sliceAxis(self: *const Reader, a: *Array, axis: usize) !void {
        var sc = Scope.init(gpa, self.s);
        defer sc.deinit();
        const lo, const hi = try self.bounds(a.*, axis);
        const part = try takeContig(self.s, a.*, try sc.arange(lo, hi, 1), @intCast(axis));
        errdefer _ = mlx.mlx_array_free(part);
        try mlx.check(mlx.mlx_array_eval(part));
        _ = mlx.mlx_array_free(a.*);
        a.* = part;
    }

    fn sliceHeads(self: *const Reader, a: *Array, axis: usize, key: []const u8) !void {
        if (!self.rank.active()) return;
        const sh = mlx.getShape(a.*);
        if (sh.len <= axis or sh[axis] != self.cfg.gdp_num_heads) return error.DistBadShape;
        try self.sliceAxis(a, axis);
        try self.release(self.raw(key));
    }

    // Slice in stored [out, in] order to preserve the transposed matmul view.
    fn sliceDense(self: *const Reader, a: *Array, cut: Cut, in_dim: u32, out_dim: u32) !void {
        const sh = mlx.getShape(a.*);
        const n = sh.len;
        if (n < 2 or sh[n - 2] != in_dim or sh[n - 1] != out_dim) return error.DistBadShape;
        switch (mlx.mlx_array_dtype(a.*)) {
            .bfloat16, .float16, .float32 => {},
            else => return error.DistQuantUnsupported,
        }
        var rows = try transposeBf16Weight(a.*, self.s);
        defer _ = mlx.mlx_array_free(rows);
        try self.sliceAxis(&rows, if (cut == .rows) n - 2 else n - 1);
        const view = try transposeBf16Weight(rows, self.s);
        errdefer _ = mlx.mlx_array_free(view);
        try mlx.check(mlx.mlx_array_eval(view));
        _ = mlx.mlx_array_free(a.*);
        a.* = view;
    }

    fn sliceFfn(self: *const Reader, w: *DenseFfnWeights, width: u32) !void {
        if (!self.rank.active()) return;
        try self.sliceDense(&w.w1.w, .rows, self.cfg.hidden_size, width);
        try self.sliceDense(&w.w2.w, .cols, width, self.cfg.hidden_size);
    }

    /// The name a pre-stacked bank (`switch_mlp.<proj>` or `experts.<proj>`) is stored under, in `buf`.
    fn stackedBankBase(self: *const Reader, buf: []u8, prefixes: []const []const u8, proj: []const u8) !?[]const u8 {
        var kb: [320]u8 = undefined;
        for (prefixes) |p| {
            inline for (.{ "switch_mlp", "mlp.switch_mlp", "experts", "mlp.experts" }) |sub| {
                const wkey = try std.fmt.bufPrint(&kb, "{s}.{s}.{s}.weight", .{ p, sub, proj });
                if (self.has(wkey)) return try std.fmt.bufPrint(buf, "{s}.{s}.{s}", .{ p, sub, proj });
            }
        }
        return null;
    }

    /// Hands a pre-stacked bank's tensors back to the source: the loaded bank holds its own handles, and the pack's keep
    /// its buffers alive for as long as the source does.
    pub fn releaseBank(self: *const Reader, prefixes: []const []const u8, proj: []const u8) void {
        var bb: [320]u8 = undefined;
        const base = (self.stackedBankBase(&bb, prefixes, proj) catch return) orelse return;
        var kb: [336]u8 = undefined;
        for ([_][]const u8{ "weight", "scales", "biases" }) |leaf| {
            const key = std.fmt.bufPrint(&kb, "{s}.{s}", .{ base, leaf }) catch continue;
            const t = self.raw(key);
            if (t.ctx != null) _ = self.src.releaseTensor(.{ .ctx = t.ctx });
        }
    }

    pub fn loadExpertBank(self: *const Reader, prefixes: []const []const u8, proj: []const u8, in_dim: u32) !ExpertBank {
        var bank = try self.readBank(prefixes, proj, in_dim);
        errdefer bank.deinit();
        if (!self.rank.active()) return bank;

        const up = std.mem.eql(u8, proj, "w1");
        const out_dim = if (up) self.cfg.moe_intermediate_size else self.cfg.moe_latent_size;
        const sh = mlx.getShape(bank.w);
        if (sh.len != 3 or sh[0] != self.cfg.num_experts) return error.DistBadShape;
        if (bank.s.ctx == null) {
            try self.sliceDense(&bank.w, if (up) .rows else .cols, in_dim, out_dim);
        } else {
            const qp = params.quantParamsFromGeometry(bank.w, bank.s, bank.b.ctx != null, in_dim) orelse return error.DistQuantUnsupported;
            if (qp.mode != .mxfp4 or bank.mode != .mxfp4 or mlx.mlx_array_dtype(bank.w) != .uint32)
                return error.DistQuantUnsupported;
            const scales = mlx.getShape(bank.s);
            if (sh[1] != out_dim or scales.len != 3 or !std.mem.eql(c_int, sh[0..2], scales[0..2])) return error.DistBadShape;
            const axis: usize = if (up) 1 else 2;
            try self.sliceAxis(&bank.w, axis);
            try self.sliceAxis(&bank.s, axis);
            self.releaseBank(prefixes, proj);
        }
        return bank;
    }

    fn readBank(self: *const Reader, prefixes: []const []const u8, proj: []const u8, in_dim: u32) !ExpertBank {
        const n_exp = self.cfg.num_experts;
        var kb: [320]u8 = undefined;

        // 1. Pre-stacked MLX bank.
        var bb: [320]u8 = undefined;
        if (try self.stackedBankBase(&bb, prefixes, proj)) |base| {
            const lin = try self.readLinear(base, in_dim, true);
            return .{ .w = lin.w, .s = lin.s, .b = lin.b, .bits = lin.bits, .group_size = lin.group_size, .mode = lin.mode };
        }

        // 2. Per-expert consolidated layout: `<p>.experts.<0..E-1>.<proj>.weight` (+ `.weight_scale` or `.scales`).
        const exp_prefix: []const u8 = blk: {
            for (prefixes) |p| {
                inline for (.{ "experts", "mlp.experts" }) |sub| {
                    const wkey = try std.fmt.bufPrint(&kb, "{s}.{s}.0.{s}.weight", .{ p, sub, proj });
                    if (self.has(wkey)) break :blk try std.fmt.bufPrint(&kb, "{s}.{s}", .{ p, sub });
                }
            }
            return error.MissingWeight;
        };
        var ep_buf: [256]u8 = undefined;
        const ep = ep_buf[0..exp_prefix.len];
        @memcpy(ep, exp_prefix);

        const w0 = self.raw(try std.fmt.bufPrint(&kb, "{s}.0.{s}.weight", .{ ep, proj }));
        const has_weight_scale = self.has(try std.fmt.bufPrint(&kb, "{s}.0.{s}.weight_scale", .{ ep, proj }));
        const packed_mxfp4 = has_weight_scale and mlx.mlx_array_dtype(w0) == .uint8;
        const has_mlx_scales = self.has(try std.fmt.bufPrint(&kb, "{s}.0.{s}.scales", .{ ep, proj }));
        const has_mlx_biases = self.has(try std.fmt.bufPrint(&kb, "{s}.0.{s}.biases", .{ ep, proj }));

        if (self.rank.active() and has_mlx_scales and has_mlx_biases) return error.DistQuantUnsupported;
        const w_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(w_vec);
        const s_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(s_vec);
        const b_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(b_vec);

        for (0..n_exp) |e| {
            const we = self.raw(try std.fmt.bufPrint(&kb, "{s}.{d}.{s}.weight", .{ ep, e, proj }));
            if (we.ctx == null) return error.MissingWeight;
            try mlx.check(mlx.mlx_vector_array_append_value(w_vec, we));
            if (has_weight_scale) {
                const se = self.raw(try std.fmt.bufPrint(&kb, "{s}.{d}.{s}.weight_scale", .{ ep, e, proj }));
                if (se.ctx == null) return error.MissingWeight;
                try mlx.check(mlx.mlx_vector_array_append_value(s_vec, se));
                if (packed_mxfp4 or self.rank.active()) {
                    // The vectors own these inputs through eval. Keeping the source handles pins a second bank per layer.
                    _ = self.src.releaseTensor(.{ .ctx = we.ctx });
                    _ = self.src.releaseTensor(.{ .ctx = se.ctx });
                }
            } else if (has_mlx_scales) {
                const se = self.raw(try std.fmt.bufPrint(&kb, "{s}.{d}.{s}.scales", .{ ep, e, proj }));
                if (se.ctx == null) return error.MissingWeight;
                _ = mlx.mlx_vector_array_append_value(s_vec, se);
                if (self.rank.active()) try self.release(se);
                if (has_mlx_biases) {
                    const be = self.raw(try std.fmt.bufPrint(&kb, "{s}.{d}.{s}.biases", .{ ep, e, proj }));
                    if (be.ctx == null) return error.MissingWeight;
                    _ = mlx.mlx_vector_array_append_value(b_vec, be);
                }
            }
            if (self.rank.active() and !has_weight_scale) try self.release(we);
        }

        // Packed OCP MXFP4 (`uint8 [N, K/2]` + `uint8 [N, K/32]` E8M0).
        if (packed_mxfp4) {
            var w_u8 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(w_u8);
            try mlx.check(mlx.mlx_stack_axis(&w_u8, w_vec, 0, self.s));
            var sc_u8 = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(sc_u8);
            try mlx.check(mlx.mlx_stack_axis(&sc_u8, s_vec, 0, self.s));

            var w_u32 = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(w_u32);
            try mlx.check(mlx.mlx_view(&w_u32, w_u8, .uint32, self.s));
            const eval_vec = mlx.mlx_vector_array_new_data(&[_]Array{ w_u32, sc_u8 }, 2);
            defer _ = mlx.mlx_vector_array_free(eval_vec);
            try mlx.check(mlx.mlx_eval(eval_vec));
            return .{ .w = w_u32, .s = sc_u8, .bits = 4, .group_size = 32, .mode = .mxfp4 };
        }

        // Per-expert MLX quantized (`scales` [+ `biases`]).
        if (has_mlx_scales) {
            const w_use = blk: {
                var w_raw = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(w_raw);
                try mlx.check(mlx.mlx_stack_axis(&w_raw, w_vec, 0, self.s));
                if (mlx.mlx_array_dtype(w_raw) == .uint8) {
                    const u32_w = try self.viewU8AsU32(w_raw);
                    _ = mlx.mlx_array_free(w_raw);
                    break :blk u32_w;
                }
                break :blk w_raw;
            };
            errdefer _ = mlx.mlx_array_free(w_use);
            var sc_st = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(sc_st);
            try mlx.check(mlx.mlx_stack_axis(&sc_st, s_vec, 0, self.s));
            var bi_st = mlx.mlx_array_new();
            errdefer if (bi_st.ctx != null) {
                _ = mlx.mlx_array_free(bi_st);
            };
            if (has_mlx_biases) try mlx.check(mlx.mlx_stack_axis(&bi_st, b_vec, 0, self.s));
            try mlx.check(mlx.mlx_array_eval(w_use));
            try mlx.check(mlx.mlx_array_eval(sc_st));
            if (bi_st.ctx != null) try mlx.check(mlx.mlx_array_eval(bi_st));
            const qp = params.computeQuantParams(self.model_qp, w_use, sc_st, if (in_dim > 0) in_dim else null);
            return .{ .w = w_use, .s = sc_st, .b = bi_st, .bits = qp.bits, .group_size = qp.group_size, .mode = qp.mode };
        }

        // Dense BF16/FP32 per-expert weights -> stack `[E, out, in]` then transpose to `[E, in, out]`.
        var stacked = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(stacked);
        try mlx.check(mlx.mlx_stack_axis(&stacked, w_vec, 0, self.s));
        var wt = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(wt);
        try mlx.check(mlx.mlx_transpose_axes(&wt, stacked, &[_]c_int{ 0, 2, 1 }, 3, self.s));
        try mlx.check(mlx.mlx_array_eval(wt));
        return .{ .w = wt };
    }
};

fn buildConvWeightF32(r: *const Reader, prefixes: []const []const u8, kernel: u32) !Array {
    var kb: [3][256]u8 = undefined;
    var keys: [3][]const u8 = undefined;
    const alts = [_][]const u8{ "self_attn.q_conv1d.weight", "self_attn.k_conv1d.weight", "self_attn.v_conv1d.weight" };
    for ([_][]const u8{ "attention.q_conv1d.weight", "attention.k_conv1d.weight", "attention.v_conv1d.weight" }, 0..) |leaf, idx| {
        keys[idx] = r.findKey(&kb[idx], prefixes, leaf) catch try r.findKey(&kb[idx], prefixes, alts[idx]);
    }
    return convWeightF32(r, &keys, kernel);
}

/// Conv weights whose rows run q, k, v in release order (three tensors, or oQ's one) as the f32 `[C, W, 1]` the
/// kernels read. A part is stored `[C, W]` (or `[C, 1, W]` / `[C, W, 1]`).
fn convWeightF32(r: *const Reader, keys: []const []const u8, kernel: u32) !Array {
    var sc = Scope.init(gpa, r.s);
    defer sc.deinit();
    var parts: [3]Array = undefined;
    for (keys, 0..) |k, idx| {
        const raw = r.raw(k);
        const f = if (mlx.mlx_array_dtype(raw) == .float32) raw else try sc.astype(raw, .float32);
        parts[idx] = try sc.reshape(f, &.{ mlx.getShape(f)[0], @intCast(kernel), 1 });
    }
    return concatConv(r, &sc, parts[0..keys.len], keys);
}

fn concatConv(r: *const Reader, sc: *Scope, parts: []Array, keys: []const []const u8) !Array {
    if (r.rank.active()) {
        for (parts) |*part| {
            const lo, const hi = try r.bounds(part.*, 0);
            part.* = try sc.slice(part.*, 0, lo, hi);
        }
        for (keys) |key| try r.release(r.raw(key));
    }
    const cat = try sc.concat(parts, 0);
    try mlx.check(mlx.mlx_array_eval(cat));
    return sc.out(cat);
}

/// Rows `(householder, head, d)` -> `(head, householder, d)`: undoes mlx-lm's `_reorder_gdp_updates`.
fn gdpRowsToHeadMajor(sc: *Scope, a: Array, cfg: *const config.Config) !Array {
    const sh = mlx.getShape(a);
    const heads: c_int = @intCast(cfg.gdp_num_heads);
    const khh: c_int = @intCast(cfg.gdp_num_householder);
    var split: [6]c_int = undefined;
    var perm: [6]c_int = undefined;
    split[0] = khh;
    split[1] = heads;
    split[2] = @divExact(sh[0], heads * khh);
    for (sh[1..], 3..) |d, i| split[i] = d;
    const n = sh.len + 2;
    for (0..n) |i| perm[i] = @intCast(i);
    perm[0] = 1;
    perm[1] = 0;
    return sc.reshape(try sc.transpose(try sc.reshape(a, split[0..n]), perm[0..n]), sh);
}

/// A GDP k/v/beta projection from mlx-lm's layout, rows back in the head-major order the kernels read.
fn gdpRowsFromMlxLm(lin: *Linear, cfg: *const config.Config, s: mlx.mlx_stream) !void {
    var sc = Scope.init(gpa, s);
    defer sc.deinit();
    if (lin.s.ctx == null) {
        // Dense weights are held as an `[in, out]` view of `[out, in]` rows.
        const rows = try gdpRowsToHeadMajor(&sc, try sc.transpose(lin.w, &.{ 1, 0 }), cfg);
        const view = try sc.transpose(rows, &.{ 1, 0 });
        try mlx.check(mlx.mlx_array_eval(view));
        _ = mlx.mlx_array_free(lin.w);
        lin.w = sc.out(view);
        return;
    }
    inline for (.{ &lin.w, &lin.s, &lin.b }) |p| if (p.ctx != null) {
        const fixed = try gdpRowsToHeadMajor(&sc, p.*, cfg);
        try mlx.check(mlx.mlx_array_eval(fixed));
        _ = mlx.mlx_array_free(p.*);
        p.* = sc.out(fixed);
    };
}

/// mlx-lm's merged `conv1d.weight` `[q|k|v, W, 1]` (k and v rows reordered) as the f32 `[C, W, 1]` the kernels read.
fn convFromMlxLm(r: *const Reader, key: []const u8, cfg: *const config.Config) !Array {
    var sc = Scope.init(gpa, r.s);
    defer sc.deinit();
    const raw_w = r.raw(key);
    const f = if (mlx.mlx_array_dtype(raw_w) == .float32) raw_w else try sc.astype(raw_w, .float32);
    const q_dim: c_int = @intCast(cfg.gdp_num_heads * cfg.gdp_qk_head_dim);
    const k_dim: c_int = @intCast(cfg.gdp_num_heads * cfg.gdp_num_householder * cfg.gdp_qk_head_dim);
    const total = mlx.getShape(f)[0];
    const q = try sc.slice(f, 0, 0, q_dim);
    const k = try gdpRowsToHeadMajor(&sc, try sc.slice(f, 0, q_dim, q_dim + k_dim), cfg);
    const v = try gdpRowsToHeadMajor(&sc, try sc.slice(f, 0, q_dim + k_dim, total), cfg);
    var parts = [_]Array{ q, k, v };
    return concatConv(r, &sc, &parts, &.{key});
}

fn loadWideConn(r: *const Reader, prefixes: []const []const u8, comptime branch: []const u8, comptime hf_branch: []const u8) !wide.Connection {
    var kb: [256]u8 = undefined;
    // mlx-lm: `attn_conn` / `ffn_conn` carry the factors already resolved from their logits.
    const mlx_lm = if (comptime std.mem.eql(u8, branch, "attention")) "attn_conn" else branch ++ "_conn";
    if (r.findKey(&kb, prefixes, mlx_lm ++ ".read_weight")) |rk| {
        const read = r.raw(rk);
        const write_w = r.raw(try r.findKey(&kb, prefixes, mlx_lm ++ ".write_weight"));
        const retain = r.raw(try r.findKey(&kb, prefixes, mlx_lm ++ ".retain_weight"));
        return wide.Connection.fromWeights(read, write_w, retain, r.cfg.num_residual_streams, r.s);
    } else |_| {}
    const rl = r.findKey(&kb, prefixes, branch ++ "_connection.reader.read_logit") catch
        try r.findKey(&kb, prefixes, hf_branch ++ "_wide_residual.read_logit");
    const r_arr = r.raw(rl);
    const wl = r.findKey(&kb, prefixes, branch ++ "_connection.writer.write_logit") catch
        try r.findKey(&kb, prefixes, hf_branch ++ "_wide_residual.write_logit");
    const w_arr = r.raw(wl);
    const retl = r.findKey(&kb, prefixes, branch ++ "_connection.writer.discount.retention_logit") catch
        try r.findKey(&kb, prefixes, hf_branch ++ "_wide_residual.retention_logit");
    const ret_arr = r.raw(retl);
    return wide.Connection.fromLogits(r_arr, w_arr, ret_arr, r.cfg.num_residual_streams, r.cfg.wide_residual_max_forget, r.s);
}

/// One DSA mixer under `prefixes`: the projections as the pack stores them (oQ's fused `qkv_proj`, else fused here) and,
/// with `indexer`, its Lightning Indexer.
pub fn loadDsa(r: *const Reader, prefixes: []const []const u8, indexer: bool) !DsaWeights {
    const cfg = r.cfg;
    var kb: [256]u8 = undefined;
    var bb: [256]u8 = undefined;
    var dw: DsaWeights = .{};
    errdefer dw.deinit();
    const q_dim = cfg.num_attention_heads * cfg.head_dim;
    if (r.findBase(&bb, prefixes, "self_attn.qkv_proj")) |base| {
        if (r.rank.active()) return error.DistFusedPackUnsupported;
        // oQ's `[wq | wk | wv]`: the fusion `fuseDsaInputs` makes of a quantized pack.
        dw.qkv_proj = try r.loadLinear(base, cfg.hidden_size);
    } else |_| {
        dw.wq = try r.loadLinearOf(prefixes, &.{ "attention.wq", "self_attn.wq", "self_attn.q_proj" }, cfg.hidden_size);
        dw.wk = try r.loadLinearOf(prefixes, &.{ "attention.wk", "self_attn.wk", "self_attn.k_proj" }, cfg.hidden_size);
        dw.wv = try r.loadLinearOf(prefixes, &.{ "attention.wv", "self_attn.wv", "self_attn.v_proj" }, cfg.hidden_size);
    }
    dw.wo = try r.loadLinearOf(prefixes, &.{ "attention.wo", "self_attn.o_proj" }, q_dim);
    if (r.rank.active()) {
        try r.sliceDense(&dw.wq.w, .rows, cfg.hidden_size, q_dim);
        try r.sliceDense(&dw.wo.w, .cols, q_dim, cfg.hidden_size);
    }
    if (indexer) {
        var ix: IndexerWeights = .{};
        errdefer ix.deinit();
        ix.q_input_norm_w = try r.share(r.findKey(&kb, prefixes, "attention.indexer.q_input_norm.weight") catch try r.findKey(&kb, prefixes, "self_attn.indexer.q_input_norm.weight"));
        ix.q_input_norm_b = try r.share(r.findKey(&kb, prefixes, "attention.indexer.q_input_norm.bias") catch try r.findKey(&kb, prefixes, "self_attn.indexer.q_input_norm.bias"));
        ix.wq_b = try r.loadLinearOf(prefixes, &.{ "attention.indexer.wq_b", "self_attn.indexer.wq_b" }, cfg.hidden_size);
        ix.wk = try r.loadLinearOf(prefixes, &.{ "attention.indexer.wk", "self_attn.indexer.wk" }, cfg.hidden_size);
        ix.k_norm_w = try r.share(r.findKey(&kb, prefixes, "attention.indexer.k_norm.weight") catch try r.findKey(&kb, prefixes, "self_attn.indexer.k_norm.weight"));
        ix.k_norm_b = try r.share(r.findKey(&kb, prefixes, "attention.indexer.k_norm.bias") catch try r.findKey(&kb, prefixes, "self_attn.indexer.k_norm.bias"));
        ix.weights_proj = try r.loadLinearOf(prefixes, &.{ "attention.indexer.weights_proj", "self_attn.indexer.weights_proj" }, cfg.hidden_size);
        dw.indexer = ix;
    }
    if (dw.qkv_proj.w.ctx == null) try fuseDsaInputs(&dw, r.s);
    return dw;
}

pub fn shouldCompact(ctx: *const abi.LoadCtx, dtype: mlx.mlx_dtype) bool {
    return dtype == .bfloat16 and ctx.memoryBound() and ctx.distOps() == null;
}

pub fn loadTrunk(ctx: *const abi.LoadCtx, cfg: *const config.Config, rank: Rank) !TrunkWeights {
    const src = ctx.weights orelse return error.NoWeightSource;
    const s: mlx.mlx_stream = .{ .ctx = ctx.stream.ctx };
    var r = Reader.init(src, cfg, s);
    r.rank = rank;

    var tw: TrunkWeights = .{};
    errdefer tw.deinit();

    // Global embedding, final norm, final wide-residual readout, and LM head.
    const embed_base: []const u8 = blk: {
        inline for (.{ "tok_embeddings", "mm_embeddings.tok_embeddings", "model.embed_tokens", "language_model.model.embed_tokens" }) |cand| {
            if (r.has(cand ++ ".weight")) break :blk cand;
        }
        return error.MissingWeight;
    };
    tw.embed = try r.loadTable(embed_base, cfg.hidden_size);

    const norm_key: []const u8 = blk: {
        inline for (.{ "norm.weight", "model.norm.weight", "language_model.model.norm.weight" }) |cand| {
            if (r.has(cand)) break :blk cand;
        }
        return error.MissingWeight;
    };
    tw.final_norm = try r.share(norm_key);
    tw.act_dtype = mlx.mlx_array_dtype(tw.final_norm);

    tw.final_read = if (r.has("model.head_read_weight"))
        try wide.Readout.fromWeight(r.raw("model.head_read_weight"), cfg.num_residual_streams, s)
    else blk: {
        inline for (.{ "wide_residual_readout.read_logit", "model.wide_residual_readout.read_logit", "language_model.model.wide_residual_readout.read_logit" }) |cand| {
            if (r.has(cand)) break :blk try wide.Readout.fromLogit(r.raw(cand), cfg.num_residual_streams, s);
        }
        return error.MissingWeight;
    };

    const head_base_opt: ?[]const u8 = blk: {
        inline for (.{ "output", "lm_head", "language_model.lm_head" }) |cand| {
            if (r.has(cand ++ ".weight")) break :blk cand;
        }
        break :blk null;
    };
    if (head_base_opt) |hb| {
        tw.lm_head = try r.loadTable(hb, cfg.hidden_size);
        tw.lm_head_tied = false;
        if (rank.active()) {
            const shape = mlx.getShape(tw.lm_head.w);
            if (shape.len != 2 or shape[0] != cfg.vocab_size or shape[1] != cfg.hidden_size) return error.DistBadShape;
            try r.sliceAxis(&tw.lm_head.w, 0);
        }
    } else if (cfg.tie_word_embeddings) {
        tw.lm_head = tw.embed;
        tw.lm_head_tied = true;
    } else return error.MissingWeight;

    tw.blocks = try gpa.alloc(BlockWeights, cfg.num_blocks);
    for (tw.blocks) |*b| b.* = .{};

    var p0_buf: [64]u8 = undefined;
    var p1_buf: [64]u8 = undefined;
    var p2_buf: [64]u8 = undefined;
    var p3_buf: [64]u8 = undefined;
    var kb: [256]u8 = undefined;
    var compacted: u32 = 0;
    var freed: usize = 0;

    for (tw.blocks, 0..) |*B, bi| {
        const spec = cfg.blocks[bi];
        const p_mix = try std.fmt.bufPrint(&p0_buf, "layers.{d}", .{spec.mixer_sublayer});
        const p_hf = try std.fmt.bufPrint(&p1_buf, "model.layers.{d}", .{bi});
        const p_lm = try std.fmt.bufPrint(&p2_buf, "language_model.model.layers.{d}", .{bi});
        var mix_prefixes_buf = [_][]const u8{ p_mix, p_hf, p_lm };
        const mix_prefixes: []const []const u8 = &mix_prefixes_buf;

        var ffn_prefixes_buf: [4][]const u8 = undefined;
        var ffn_prefixes: []const []const u8 = undefined;
        if (spec.ffn_sublayer) |fs| {
            const p_ffn = try std.fmt.bufPrint(&p3_buf, "layers.{d}", .{fs});
            ffn_prefixes_buf = .{ p_ffn, p_mix, p_hf, p_lm };
            ffn_prefixes = &ffn_prefixes_buf;
        } else {
            ffn_prefixes = mix_prefixes;
        }

        // Pre-mixer wide residual + norm.
        B.attn_conn = try loadWideConn(&r, mix_prefixes, "attention", "attention");
        const an_key = r.findKey(&kb, mix_prefixes, "attention_norm.weight") catch
            try r.findKey(&kb, mix_prefixes, "input_layernorm.weight");
        B.attn_norm = try r.share(an_key);

        // Mixer weights.
        switch (spec.mixer) {
            .gdp => {
                var gw: GdpWeights = .{};
                errdefer gw.deinit();
                const out_dim = cfg.gdp_num_heads * cfg.gdp_v_head_dim;
                const hs = cfg.hidden_size;
                gw.wo = try r.loadLinearOf(mix_prefixes, &.{ "attention.wo", "self_attn.o_proj", "linear_attn.o_proj" }, out_dim);
                var bb: [256]u8 = undefined;
                if (r.findBase(&bb, mix_prefixes, "self_attn.wqkv_gate")) |base| {
                    if (rank.active()) return error.DistFusedPackUnsupported;
                    // oMLX's oQ export concatenates the release tensors in order, so its rows are the fusion's.
                    gw.in_proj = try r.loadLinear(base, hs);
                    gw.decay_beta = try r.loadLinearAny(mix_prefixes, "self_attn.w_decay_beta", hs);
                    gw.conv_w_f32 = try convWeightF32(&r, &.{try r.findKey(&kb, mix_prefixes, "self_attn.conv1d.weight")}, cfg.gdp_conv_kernel);
                } else |_| {
                    gw.wq = try r.loadLinearOf(mix_prefixes, &.{ "attention.wq", "self_attn.wq", "linear_attn.q_proj" }, hs);
                    gw.wk = try r.loadLinearOf(mix_prefixes, &.{ "attention.wk", "self_attn.wk", "linear_attn.k_proj" }, hs);
                    gw.wv = try r.loadLinearOf(mix_prefixes, &.{ "attention.wv", "self_attn.wv", "linear_attn.v_proj" }, hs);
                    gw.wo_gate = try r.loadLinearOf(mix_prefixes, &.{ "attention.wo_gate", "self_attn.wo_gate", "linear_attn.o_gate" }, hs);
                    gw.w_decay = try r.loadLinearOf(mix_prefixes, &.{ "attention.w_decay", "self_attn.w_decay", "linear_attn.decay_proj" }, hs);
                    gw.w_beta = try r.loadLinearOf(mix_prefixes, &.{ "attention.w_beta", "self_attn.w_beta", "linear_attn.beta_proj" }, hs);
                    const merged_conv: ?[]const u8 = r.findKey(&kb, mix_prefixes, "linear_attn.conv1d.weight") catch null;
                    if (merged_conv != null) {
                        inline for (.{ &gw.wk, &gw.wv, &gw.w_beta }) |lin| try gdpRowsFromMlxLm(lin, cfg, s);
                        gw.conv_w_f32 = try convFromMlxLm(&r, merged_conv.?, cfg);
                    } else {
                        gw.conv_w_f32 = try buildConvWeightF32(&r, mix_prefixes, cfg.gdp_conv_kernel);
                    }
                    const inputs = [_]*Linear{ &gw.wq, &gw.wk, &gw.wv, &gw.wo_gate, &gw.w_decay, &gw.w_beta };
                    if (rank.active()) {
                        const h = cfg.gdp_num_heads;
                        const k = cfg.gdp_num_householder;
                        const q = h * cfg.gdp_qk_head_dim;
                        const widths = [_]u32{ q, q * k, out_dim * k, out_dim, h, h * k };
                        for (inputs, widths) |lin, width|
                            try r.sliceDense(&lin.w, .rows, hs, width);
                        try r.sliceDense(&gw.wo.w, .cols, out_dim, hs);
                    }
                    if (try tryFuseLinears(s, &inputs)) |fused| {
                        gw.in_proj = fused;
                    }
                }
                const al_key = try r.findKeyOf(&kb, mix_prefixes, &.{ "attention.decay.A_log", "self_attn.A_log", "linear_attn.A_log" });
                gw.exp_a = blk: {
                    const a_log = try r.shareF32(al_key);
                    defer _ = mlx.mlx_array_free(a_log);
                    var ea = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(ea);
                    try mlx.check(mlx.mlx_exp(&ea, a_log, s));
                    try mlx.check(mlx.mlx_array_eval(ea));
                    break :blk ea;
                };
                try r.sliceHeads(&gw.exp_a, 0, al_key);
                const dt_key = try r.findKeyOf(&kb, mix_prefixes, &.{ "attention.decay.dt_bias", "self_attn.dt_bias", "linear_attn.dt_bias" });
                gw.dt_bias = try r.shareF32(dt_key);
                try r.sliceHeads(&gw.dt_bias, 0, dt_key);
                const on_key = try r.findKeyOf(&kb, mix_prefixes, &.{ "attention.o_norm.weight", "self_attn.o_norm.weight", "linear_attn.o_norm" });
                gw.o_norm_f32 = blk: {
                    const on_f32 = try r.shareF32(on_key);
                    defer _ = mlx.mlx_array_free(on_f32);
                    var on_4d = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(on_4d);
                    try mlx.check(mlx.mlx_reshape(&on_4d, on_f32, &[_]c_int{ 1, 1, @intCast(cfg.gdp_num_heads), @intCast(cfg.gdp_v_head_dim) }, 4, s));
                    try mlx.check(mlx.mlx_array_eval(on_4d));
                    break :blk on_4d;
                };
                try r.sliceHeads(&gw.o_norm_f32, 2, on_key);
                B.mixer = .{ .gdp = gw };
            },
            .dsa => B.mixer = .{ .dsa = try loadDsa(&r, mix_prefixes, spec.dsa_sharing == .full) },
        }

        // FFN / Shortcut Latent MoE weights.
        if (spec.ffn != .none) {
            B.ffn_conn = try loadWideConn(&r, ffn_prefixes, "ffn", "ffn");
            const fn_key = r.findKey(&kb, ffn_prefixes, "ffn_norm.weight") catch
                try r.findKey(&kb, ffn_prefixes, "post_attention_layernorm.weight");
            B.ffn_norm = try r.share(fn_key);

            switch (spec.ffn) {
                .none => unreachable,
                .dense => {
                    var df: DenseFfnWeights = .{};
                    errdefer df.deinit();
                    df.w1 = try r.loadLinearOf(ffn_prefixes, &.{ "ffn.ffn.w1", "feed_forward.w1", "mlp.w1" }, cfg.hidden_size);
                    df.w2 = try r.loadLinearOf(ffn_prefixes, &.{ "ffn.ffn.w2", "feed_forward.w2", "mlp.w2" }, cfg.intermediate_size);
                    try r.sliceFfn(&df, cfg.intermediate_size);
                    B.ffn = .{ .dense = df };
                },
                .moe => {
                    var mw: MoeWeights = .{};
                    errdefer mw.deinit();
                    mw.shortcut_read = if (r.findKey(&kb, ffn_prefixes, "shortcut_read_weight")) |k|
                        try wide.Readout.fromWeight(r.raw(k), cfg.num_residual_streams, s)
                    else |_|
                        try wide.Readout.fromLogit(r.raw(try r.findKeyOf(&kb, ffn_prefixes, &.{ "shortcut_moe_reader.read_logit", "shortcut_moe_connection.reader.read_logit", "mlp.shortcut_wide_residual.read_logit" })), cfg.num_residual_streams, s);
                    const sn_key = try r.findKeyOf(&kb, ffn_prefixes, &.{ "shortcut_moe_pre_norm.weight", "mlp.shortcut_norm.weight", "shortcut_pre_norm.weight" });
                    mw.shortcut_norm = try r.share(sn_key);

                    // Router gate weight kept as FP32 `[H, E]` (pre-transposed) for FP32 router compute.
                    const gk = r.findKey(&kb, ffn_prefixes, "gate.weight") catch try r.findKey(&kb, ffn_prefixes, "mlp.gate.weight");
                    mw.gate_f32_t = gblk: {
                        const gf = try r.shareF32(gk);
                        defer _ = mlx.mlx_array_free(gf);
                        var gt = mlx.mlx_array_new();
                        errdefer _ = mlx.mlx_array_free(gt);
                        try mlx.check(mlx.mlx_transpose_axes(&gt, gf, &[_]c_int{ 1, 0 }, 2, s));
                        try mlx.check(mlx.mlx_array_eval(gt));
                        break :gblk gt;
                    };

                    if (cfg.use_load_balancing_bias) {
                        const bk = r.findKey(&kb, ffn_prefixes, "router_biases") catch try r.findKey(&kb, ffn_prefixes, "mlp.router_biases");
                        mw.router_biases = try r.shareF32(bk);
                    }

                    mw.down_proj = try r.loadLinearOf(ffn_prefixes, &.{ "routed_expert_down_proj", "mlp.routed_expert_down_proj" }, cfg.hidden_size);
                    mw.expert_norm = try r.share(r.findKey(&kb, ffn_prefixes, "routed_expert_norm.weight") catch try r.findKey(&kb, ffn_prefixes, "mlp.routed_expert_norm.weight"));
                    mw.up_proj = try r.loadLinearOf(ffn_prefixes, &.{ "routed_expert_up_proj", "mlp.routed_expert_up_proj" }, cfg.moe_latent_size);

                    if (cfg.num_shared_experts > 0) {
                        const shared_inter = cfg.moe_intermediate_size * cfg.num_shared_experts;
                        var sh: DenseFfnWeights = .{};
                        errdefer sh.deinit();
                        sh.w1 = try r.loadLinearOf(ffn_prefixes, &.{ "shared_experts.w1", "mlp.shared_experts.w1" }, cfg.hidden_size);
                        sh.w2 = try r.loadLinearOf(ffn_prefixes, &.{ "shared_experts.w2", "mlp.shared_experts.w2" }, shared_inter);
                        try r.sliceFfn(&sh, shared_inter);
                        mw.shared = sh;
                    }

                    mw.w1 = try r.loadExpertBank(ffn_prefixes, "w1", cfg.moe_latent_size);
                    mw.w2 = try r.loadExpertBank(ffn_prefixes, "w2", cfg.moe_intermediate_size);
                    // A wide batch rebuilds the dense experts it routes to (a third of a many-chat decode): compact
                    // only where the dense banks cost served context.
                    if (shouldCompact(ctx, tw.act_dtype)) {
                        const saved = try compactBanks(&r, &mw, ffn_prefixes);
                        if (saved > 0) {
                            compacted += 1;
                            freed += saved;
                        }
                    }
                    B.ffn = .{ .moe = mw };
                },
            }
        }
    }

    tw.shed = freed;
    if (compacted > 0) log.info("[nemochonk] compact experts: {d} layers hold {d:.1} GiB less\n", .{ compacted, @as(f64, @floatFromInt(freed)) / (1 << 30) });
    return tw;
}

/// Swaps a layer's MXFP4 banks for their compact form where its dead channels pay for it, and hands the pack's tensors
/// back so only the compact form stays resident. Returns the bytes it saved (0 = left as it was).
pub fn compactBanks(r: *const Reader, mw: *MoeWeights, ffn_prefixes: []const []const u8) !usize {
    inline for (.{ &mw.w1, &mw.w2 }) |bk| if (bk.mode != .mxfp4 or bk.bits != 4 or bk.group_size != 32) return 0;
    const bank = (try compact.pack(r.s, mw.w1.w, mw.w1.s, mw.w2.w, mw.w2.s)) orelse return 0;
    mw.w1.deinit();
    mw.w2.deinit();
    mw.w1 = .{ .bits = 4, .group_size = 32, .mode = .mxfp4 };
    mw.w2 = mw.w1;
    mw.compact = bank;
    r.releaseBank(ffn_prefixes, "w1");
    r.releaseBank(ffn_prefixes, "w2");
    return bank.dense_bytes -| bank.bytes();
}

const device = @import("../../mlx/device.zig");

fn soloLatent(dev: device.Device, shape: []const c_int, n: c_int) bool {
    return n == 768 and dev.gen == 17 and dev.dies == 2 and dev.nax and std.mem.eql(c_int, shape, &.{ 1, 1, 3072 });
}

test "nemochonk solo latent projection only spreads Nano down on dual-die M5" {
    const ultra: device.Device = .{ .gen = 17, .dies = 2, .nax = true };
    try std.testing.expect(soloLatent(ultra, &.{ 1, 1, 3072 }, 768));
    try std.testing.expect(!soloLatent(ultra, &.{ 1, 2, 3072 }, 768));
    try std.testing.expect(!soloLatent(ultra, &.{ 2, 1, 3072 }, 768));
    try std.testing.expect(!soloLatent(ultra, &.{ 1, 1, 3072 }, 4096));
    try std.testing.expect(!soloLatent(.{ .gen = 17, .nax = true }, &.{ 1, 1, 3072 }, 768));
}

test "nemochonk weights: a packed expert bank outlives its individual resident tensors" {
    const resident = @import("../../sdk/weights/resident.zig");
    const testing = std.testing;
    var res = resident.Resident.adopt(resident.Weights.init(testing.allocator));
    defer res.deinit();
    inline for (.{ "0", "1" }, 0..) |id, i| {
        const base = "layers.6.experts." ++ id ++ ".w1";
        const q: [16]u8 = @splat(@intCast(1 + i));
        const scale = [_]u8{@intCast(126 + i)};
        try res.weights.put(base ++ ".weight", mlx.mlx_array_new_data(&q, &[_]c_int{ 1, 16 }, 2, .uint8));
        try res.weights.put(base ++ ".weight_scale", mlx.mlx_array_new_data(&scale, &[_]c_int{ 1, 1 }, 2, .uint8));
    }
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const src = res.source();
    const r = Reader.init(&src, &.{ .num_experts = 2 }, s);
    var bank = try r.loadExpertBank(&.{"layers.6"}, "w1", 32);
    defer bank.deinit();
    try testing.expectEqual(0, res.weights.map.count());
    try testing.expectEqualSlices(u8, &.{ 126, 127 }, mlx.mlx_array_data_uint8(bank.s).?[0..2]);
    const q = mlx.mlx_array_data_uint32(bank.w).?;
    try testing.expectEqual(0x01010101, q[0]);
    try testing.expectEqual(0x02020202, q[7]);
}

test "nemochonk tensor: a BF16 column cut stores signed zeros in row order" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var weights = @import("../../sdk/weights/resident.zig").Weights.init(std.testing.allocator);
    defer weights.deinit();
    var r = Reader.init(&weights.source(), &.{}, s);
    r.rank = .{ .rank = 1, .world_size = 2 };
    const bits = [_]u16{ 0, 0, 0x8000, 0, 0, 0, 0x8000, 0 };
    var a = mlx.mlx_array_new_data(&bits, &[_]c_int{ 2, 4 }, 2, .bfloat16);
    defer _ = mlx.mlx_array_free(a);
    try r.sliceAxis(&a, 1);
    try std.testing.expectEqualSlices(u16, &.{ 0x8000, 0, 0x8000, 0 }, mlx.mlx_array_data_bfloat16(a).?[0..4]);
}
