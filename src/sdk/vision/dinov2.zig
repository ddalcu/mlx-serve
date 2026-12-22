//! DINOv2 ViT image encoder supporting both Hunyuan3D-2.1 and FLiTo layouts.
//!
//! - `split_qkv` (Hunyuan3D-2.1 `conditioner.safetensors`): fp16 compute (supports dense and
//!   affine-quantized linears), `layers.{i}.attn.{q,k,v,out}`, `layers.{i}.ls{1,2}`,
//!   `patch_embed.{weight,bias}` (OIHW transposed to OHWI at load), final affine LayerNorm.
//! - `fused_qkv` (FLiTo `dinov2.safetensors`): fp32 compute, `blocks.{i}.attn.{linear_qkv,linear_out}`,
//!   `blocks.{i}.ls{1,2}.gamma`, `patch_embed.proj.{weight,bias}` (OHWI), optional register tokens
//!   (excluded from `pos_embed`), multi-layer tap concatenation with optional non-affine LayerNorm,
//!   and per-block eval boundaries.
//!
//! Both modes use exact (erf) GELU and add `pos_embed` only to `[CLS, patches]`.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const scope_mod = @import("../../mlx/scope.zig");
const gelu_blk = @import("../blocks/mlp/gelu.zig");
const graph_call = @import("../media/graph_call.zig").call;
const log = @import("../util/log.zig");
const quant_params = @import("../quant/params.zig");
const resident = @import("../weights/resident.zig");

const A = mlx.mlx_array;
const S = mlx.mlx_stream;
const Scope = scope_mod.Scope;
const Weights = resident.Weights;
const NONE = A{ .ctx = null };

pub const MAX_TAPS: usize = 8;

pub const Layout = enum {
    split_qkv,
    fused_qkv,
};

pub const Cfg = struct {
    hidden: u32 = 1024,
    layers: u32 = 24,
    heads: u32 = 16,
    patch: u32 = 14,
    image_size: u32 = 518,
    mlp_hidden: u32 = 0, // 0 => 4 * hidden
    num_register_tokens: u32 = 0,
    ln_eps: f32 = 1e-6,
    concat_ln_eps: f32 = 1e-5,
    act_dtype: mlx.mlx_dtype = .float16,
    layout: Layout = .split_qkv,
    apply_final_norm: bool = true,
    use_cls: bool = true,
    use_registers: bool = true,
    normalize_concat_tokens: bool = false,
    tap_layers: [MAX_TAPS]u32 = @splat(0),
    num_taps: u32 = 0, // 0 => return final layer output
    eval_per_block: bool = false,

    pub fn headDim(self: Cfg) u32 {
        return self.hidden / self.heads;
    }

    pub fn mlpDim(self: Cfg) u32 {
        return if (self.mlp_hidden > 0) self.mlp_hidden else self.hidden * 4;
    }

    pub fn posEmbedTokens(self: Cfg) u32 {
        const side = self.image_size / self.patch;
        return side * side + 1;
    }

    pub fn numExtraTokens(self: Cfg) u32 {
        return (if (self.use_cls) @as(u32, 1) else 0) +
            (if (self.use_registers) self.num_register_tokens else 0);
    }
};

fn ownWeight(w: *const Weights, key: []const u8) !A {
    const a = w.get(key) orelse {
        log.err("[dinov2] MISSING WEIGHT: {s}\n", .{key});
        return error.MissingDinoWeight;
    };
    var o = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_array_set(&o, a));
    return o;
}

fn ownOpt(w: *const Weights, key: []const u8) ?A {
    const a = w.get(key) orelse return null;
    var o = mlx.mlx_array_new();
    mlx.check(mlx.mlx_array_set(&o, a)) catch {
        _ = mlx.mlx_array_free(o);
        return null;
    };
    return o;
}

fn asDtype(sc: *Scope, x: A, dt: mlx.mlx_dtype) !A {
    return if (mlx.mlx_array_dtype(x) == dt) x else sc.astype(x, dt);
}

fn castOwned(raw: A, dt: mlx.mlx_dtype, s: S) !A {
    var o = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(o);
    if (mlx.mlx_array_dtype(raw) == dt) {
        try mlx.check(mlx.mlx_array_set(&o, raw));
    } else {
        try mlx.check(mlx.mlx_astype(&o, raw, dt, s));
    }
    try mlx.check(mlx.mlx_array_eval(o));
    return o;
}

fn loadNormVec(w: *const Weights, key: []const u8, s: S) !A {
    const raw = try ownWeight(w, key);
    defer _ = mlx.mlx_array_free(raw);
    return castOwned(raw, .float32, s);
}

fn loadActVec(w: *const Weights, key: []const u8, dt: mlx.mlx_dtype, s: S) !A {
    const raw = try ownWeight(w, key);
    defer _ = mlx.mlx_array_free(raw);
    return castOwned(raw, dt, s);
}

/// Dense or affine-quantized linear layer in the encoder's compute dtype.
const DinoLinear = struct {
    quantized: bool,
    w: A, // quantized: packed [out, in*bits/32]; dense: pre-transposed [in, out]
    scales: A = NONE,
    biases: A = NONE,
    add_bias: ?A = null,
    bits: u32 = 0,
    group_size: u32 = 0,
    act_dtype: mlx.mlx_dtype,

    fn load(w: *const Weights, a: std.mem.Allocator, prefix: []const u8, in_features: u32, act_dtype: mlx.mlx_dtype, s: S) !DinoLinear {
        const wk = try std.fmt.allocPrint(a, "{s}.weight", .{prefix});
        defer a.free(wk);
        const sk = try std.fmt.allocPrint(a, "{s}.scales", .{prefix});
        defer a.free(sk);
        const bk = try std.fmt.allocPrint(a, "{s}.biases", .{prefix});
        defer a.free(bk);
        const ak = try std.fmt.allocPrint(a, "{s}.bias", .{prefix});
        defer a.free(ak);

        if (ownOpt(w, sk)) |scales| {
            errdefer _ = mlx.mlx_array_free(scales);
            const weight = try ownWeight(w, wk);
            errdefer _ = mlx.mlx_array_free(weight);
            const biases = try ownWeight(w, bk);
            errdefer _ = mlx.mlx_array_free(biases);
            const qp = quant_params.affineParamsFromGeometry(weight, scales, in_features) orelse return error.BadDinoWeights;
            const bits = qp.bits;
            const gs = qp.group_size;
            const bias = if (ownOpt(w, ak)) |raw_b| blk: {
                defer _ = mlx.mlx_array_free(raw_b);
                break :blk try castOwned(raw_b, act_dtype, s);
            } else null;
            return .{
                .quantized = true,
                .w = weight,
                .scales = scales,
                .biases = biases,
                .add_bias = bias,
                .bits = bits,
                .group_size = gs,
                .act_dtype = act_dtype,
            };
        }

        const raw = try ownWeight(w, wk);
        defer _ = mlx.mlx_array_free(raw);
        var t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(t);
        try mlx.check(mlx.mlx_transpose_axes(&t, raw, &[_]c_int{ 1, 0 }, 2, s));
        var tc = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(tc);
        try mlx.check(mlx.mlx_contiguous(&tc, t, false, s));
        try mlx.check(mlx.mlx_array_eval(tc));
        const wt = try castOwned(tc, act_dtype, s);
        errdefer _ = mlx.mlx_array_free(wt);
        const bias = if (ownOpt(w, ak)) |raw_b| blk: {
            defer _ = mlx.mlx_array_free(raw_b);
            break :blk try castOwned(raw_b, act_dtype, s);
        } else null;
        return .{ .quantized = false, .w = wt, .add_bias = bias, .act_dtype = act_dtype };
    }

    fn deinit(self: *DinoLinear) void {
        _ = mlx.mlx_array_free(self.w);
        if (self.quantized) {
            _ = mlx.mlx_array_free(self.scales);
            _ = mlx.mlx_array_free(self.biases);
        }
        if (self.add_bias) |b| _ = mlx.mlx_array_free(b);
    }

    fn forward(self: *const DinoLinear, sc: *Scope, x: A) !A {
        const xd = try asDtype(sc, x, self.act_dtype);
        var o = if (self.quantized)
            try sc.qmm(xd, self.w, self.scales, self.biases, self.group_size, self.bits)
        else
            try sc.matmul(xd, self.w);
        if (self.add_bias) |b| o = try sc.add(o, b);
        return o;
    }
};

const LayerAttn = union(Layout) {
    split_qkv: struct {
        q: DinoLinear,
        k: DinoLinear,
        v: DinoLinear,
        o: DinoLinear,
    },
    fused_qkv: struct {
        qkv: DinoLinear,
        o: DinoLinear,
    },

    fn deinit(self: *LayerAttn) void {
        switch (self.*) {
            .split_qkv => |*a| {
                a.q.deinit();
                a.k.deinit();
                a.v.deinit();
                a.o.deinit();
            },
            .fused_qkv => |*a| {
                a.qkv.deinit();
                a.o.deinit();
            },
        }
    }
};

const DinoLayer = struct {
    ln1_w: A,
    ln1_b: A,
    attn: LayerAttn,
    ls1: A,
    ln2_w: A,
    ln2_b: A,
    fc1: DinoLinear,
    fc2: DinoLinear,
    ls2: A,

    fn deinit(self: *DinoLayer) void {
        _ = mlx.mlx_array_free(self.ln1_w);
        _ = mlx.mlx_array_free(self.ln1_b);
        self.attn.deinit();
        _ = mlx.mlx_array_free(self.ls1);
        _ = mlx.mlx_array_free(self.ln2_w);
        _ = mlx.mlx_array_free(self.ln2_b);
        self.fc1.deinit();
        self.fc2.deinit();
        _ = mlx.mlx_array_free(self.ls2);
    }
};

pub const Encoder = struct {
    cfg: Cfg,
    allocator: std.mem.Allocator,
    cls_token: A, // [1, 1, H]
    register_tokens: ?A, // [1, R, H]
    pos_embed: A, // [1, 1 + side^2, H]
    patch_w: A, // [H, P, P, 3] (NHWC conv layout)
    patch_b: ?A, // [H]
    layers: []DinoLayer,
    norm_w: ?A,
    norm_b: ?A,

    pub fn loadFile(gpa: std.mem.Allocator, cfg: Cfg, model_dir: []const u8, filename: []const u8, s: S) !Encoder {
        var w = try resident.loadWeightsFile(gpa, model_dir, filename);
        defer w.deinit();
        return load(gpa, &w, cfg, s);
    }

    /// Borrows `w` (copies/casts needed handles so caller can `w.deinit()` immediately).
    pub fn load(gpa: std.mem.Allocator, w: *const Weights, cfg: Cfg, s: S) !Encoder {
        if (cfg.num_taps > MAX_TAPS or cfg.heads == 0 or cfg.hidden % cfg.heads != 0) return error.InvalidConfig;
        const dt = cfg.act_dtype;
        const cls_token = try loadActVec(w, "cls_token", dt, s);
        errdefer _ = mlx.mlx_array_free(cls_token);

        const register_tokens = if (cfg.num_register_tokens > 0)
            try loadActVec(w, "register_tokens", dt, s)
        else
            null;
        errdefer if (register_tokens) |rt| {
            _ = mlx.mlx_array_free(rt);
        };

        const pos_embed = try loadActVec(w, "pos_embed", dt, s);
        errdefer _ = mlx.mlx_array_free(pos_embed);
        if (cfg.image_size > 0 and mlx.getShape(pos_embed)[1] != @as(c_int, @intCast(cfg.posEmbedTokens()))) {
            log.err("[dinov2] pos_embed token count {d} != expected {d}\n", .{ mlx.getShape(pos_embed)[1], cfg.posEmbedTokens() });
            return error.BadDinoWeights;
        }

        const patch_w = blk: {
            const key = switch (cfg.layout) {
                .split_qkv => "patch_embed.weight",
                .fused_qkv => "patch_embed.proj.weight",
            };
            const raw = try ownWeight(w, key);
            defer _ = mlx.mlx_array_free(raw);
            if (cfg.layout == .split_qkv) {
                // PyTorch [O, I, kH, kW] -> MLX conv2d [O, kH, kW, I]
                var t = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(t);
                try mlx.check(mlx.mlx_transpose_axes(&t, raw, &[_]c_int{ 0, 2, 3, 1 }, 4, s));
                var tc = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(tc);
                try mlx.check(mlx.mlx_contiguous(&tc, t, false, s));
                try mlx.check(mlx.mlx_array_eval(tc));
                break :blk try castOwned(tc, dt, s);
            }
            break :blk try castOwned(raw, dt, s);
        };
        errdefer _ = mlx.mlx_array_free(patch_w);

        const patch_b_key = switch (cfg.layout) {
            .split_qkv => "patch_embed.bias",
            .fused_qkv => "patch_embed.proj.bias",
        };
        const patch_b = if (ownOpt(w, patch_b_key)) |raw| blk: {
            defer _ = mlx.mlx_array_free(raw);
            break :blk try castOwned(raw, dt, s);
        } else null;
        errdefer if (patch_b) |pb| {
            _ = mlx.mlx_array_free(pb);
        };

        const layers = try gpa.alloc(DinoLayer, cfg.layers);
        var loaded: usize = 0;
        errdefer {
            for (layers[0..loaded]) |*l| l.deinit();
            gpa.free(layers);
        }

        const H = cfg.hidden;
        const mlp_dim = cfg.mlpDim();
        for (layers, 0..) |*layer, i| {
            const pfx = switch (cfg.layout) {
                .split_qkv => try std.fmt.allocPrint(gpa, "layers.{d}", .{i}),
                .fused_qkv => try std.fmt.allocPrint(gpa, "blocks.{d}", .{i}),
            };
            defer gpa.free(pfx);

            const n1w = try std.fmt.allocPrint(gpa, "{s}.norm1.weight", .{pfx});
            defer gpa.free(n1w);
            const n1b = try std.fmt.allocPrint(gpa, "{s}.norm1.bias", .{pfx});
            defer gpa.free(n1b);
            const n2w = try std.fmt.allocPrint(gpa, "{s}.norm2.weight", .{pfx});
            defer gpa.free(n2w);
            const n2b = try std.fmt.allocPrint(gpa, "{s}.norm2.bias", .{pfx});
            defer gpa.free(n2b);
            const l1k = switch (cfg.layout) {
                .split_qkv => try std.fmt.allocPrint(gpa, "{s}.ls1", .{pfx}),
                .fused_qkv => try std.fmt.allocPrint(gpa, "{s}.ls1.gamma", .{pfx}),
            };
            defer gpa.free(l1k);
            const l2k = switch (cfg.layout) {
                .split_qkv => try std.fmt.allocPrint(gpa, "{s}.ls2", .{pfx}),
                .fused_qkv => try std.fmt.allocPrint(gpa, "{s}.ls2.gamma", .{pfx}),
            };
            defer gpa.free(l2k);
            const kf1 = try std.fmt.allocPrint(gpa, "{s}.mlp.fc1", .{pfx});
            defer gpa.free(kf1);
            const kf2 = try std.fmt.allocPrint(gpa, "{s}.mlp.fc2", .{pfx});
            defer gpa.free(kf2);

            const ln1_w = try loadNormVec(w, n1w, s);
            errdefer _ = mlx.mlx_array_free(ln1_w);
            const ln1_b = try loadNormVec(w, n1b, s);
            errdefer _ = mlx.mlx_array_free(ln1_b);
            const ln2_w = try loadNormVec(w, n2w, s);
            errdefer _ = mlx.mlx_array_free(ln2_w);
            const ln2_b = try loadNormVec(w, n2b, s);
            errdefer _ = mlx.mlx_array_free(ln2_b);
            const ls1 = try loadActVec(w, l1k, dt, s);
            errdefer _ = mlx.mlx_array_free(ls1);
            const ls2 = try loadActVec(w, l2k, dt, s);
            errdefer _ = mlx.mlx_array_free(ls2);

            var attn: LayerAttn = switch (cfg.layout) {
                .split_qkv => blk: {
                    const kq = try std.fmt.allocPrint(gpa, "{s}.attn.q", .{pfx});
                    defer gpa.free(kq);
                    const kk = try std.fmt.allocPrint(gpa, "{s}.attn.k", .{pfx});
                    defer gpa.free(kk);
                    const kv = try std.fmt.allocPrint(gpa, "{s}.attn.v", .{pfx});
                    defer gpa.free(kv);
                    const ko = try std.fmt.allocPrint(gpa, "{s}.attn.out", .{pfx});
                    defer gpa.free(ko);
                    var q = try DinoLinear.load(w, gpa, kq, H, dt, s);
                    errdefer q.deinit();
                    var k = try DinoLinear.load(w, gpa, kk, H, dt, s);
                    errdefer k.deinit();
                    var v = try DinoLinear.load(w, gpa, kv, H, dt, s);
                    errdefer v.deinit();
                    const o = try DinoLinear.load(w, gpa, ko, H, dt, s);
                    break :blk .{ .split_qkv = .{ .q = q, .k = k, .v = v, .o = o } };
                },
                .fused_qkv => blk: {
                    const kqkv = try std.fmt.allocPrint(gpa, "{s}.attn.linear_qkv", .{pfx});
                    defer gpa.free(kqkv);
                    const ko = try std.fmt.allocPrint(gpa, "{s}.attn.linear_out", .{pfx});
                    defer gpa.free(ko);
                    var qkv = try DinoLinear.load(w, gpa, kqkv, H, dt, s);
                    errdefer qkv.deinit();
                    const o = try DinoLinear.load(w, gpa, ko, H, dt, s);
                    break :blk .{ .fused_qkv = .{ .qkv = qkv, .o = o } };
                },
            };
            errdefer attn.deinit();

            var fc1 = try DinoLinear.load(w, gpa, kf1, H, dt, s);
            errdefer fc1.deinit();
            const fc2 = try DinoLinear.load(w, gpa, kf2, mlp_dim, dt, s);

            layer.* = .{
                .ln1_w = ln1_w,
                .ln1_b = ln1_b,
                .attn = attn,
                .ls1 = ls1,
                .ln2_w = ln2_w,
                .ln2_b = ln2_b,
                .fc1 = fc1,
                .fc2 = fc2,
                .ls2 = ls2,
            };
            loaded += 1;
        }

        const norm_w = if (cfg.apply_final_norm) try loadNormVec(w, "norm.weight", s) else null;
        errdefer if (norm_w) |nw| {
            _ = mlx.mlx_array_free(nw);
        };
        const norm_b = if (cfg.apply_final_norm) try loadNormVec(w, "norm.bias", s) else null;

        return .{
            .cfg = cfg,
            .allocator = gpa,
            .cls_token = cls_token,
            .register_tokens = register_tokens,
            .pos_embed = pos_embed,
            .patch_w = patch_w,
            .patch_b = patch_b,
            .layers = layers,
            .norm_w = norm_w,
            .norm_b = norm_b,
        };
    }

    pub fn deinit(self: *Encoder) void {
        _ = mlx.mlx_array_free(self.cls_token);
        if (self.register_tokens) |rt| _ = mlx.mlx_array_free(rt);
        _ = mlx.mlx_array_free(self.pos_embed);
        _ = mlx.mlx_array_free(self.patch_w);
        if (self.patch_b) |pb| _ = mlx.mlx_array_free(pb);
        for (self.layers) |*l| l.deinit();
        self.allocator.free(self.layers);
        if (self.norm_w) |nw| _ = mlx.mlx_array_free(nw);
        if (self.norm_b) |nb| _ = mlx.mlx_array_free(nb);
    }

    /// Encode ImageNet-normalized NHWC pixels `[B, H, W, 3]`.
    /// Returns a newly owned handle in `cfg.act_dtype` that the caller frees.
    pub fn encode(self: *const Encoder, s: S, pixels_nhwc: A) !A {
        var sc = Scope.init(self.allocator, s);
        defer sc.deinit();

        const c = self.cfg;
        const dt = c.act_dtype;
        const x_in = try asDtype(&sc, pixels_nhwc, dt);
        const sh = mlx.getShape(x_in);
        const b = sh[0];
        const ps: c_int = @intCast(c.patch);
        const ph = @divExact(sh[1], ps);
        const pw = @divExact(sh[2], ps);
        const n_patches = ph * pw;
        const d: c_int = @intCast(c.hidden);

        var conv_out = mlx.mlx_array_new();
        const convd = try sc.res(mlx.mlx_conv2d(&conv_out, x_in, self.patch_w, ps, ps, 0, 0, 1, 1, 1, sc.s), &conv_out);
        var patches = try sc.reshape(convd, &.{ b, n_patches, d });
        if (self.patch_b) |pb| patches = try sc.add(patches, pb);

        // Add pos_embed ONLY to [CLS, patches]; registers (if present) receive NO pos_embed.
        var tokens = if (self.register_tokens) |reg_w| blk: {
            const cls_pe = try sc.slice(self.pos_embed, 1, 0, 1);
            const patch_pe = try sc.slice(self.pos_embed, 1, 1, 1 + n_patches);
            const cls = try sc.add(try sc.broadcast(self.cls_token, &.{ b, 1, d }), cls_pe);
            patches = try sc.add(patches, patch_pe);
            const nr: c_int = @intCast(c.num_register_tokens);
            const regs = try sc.broadcast(reg_w, &.{ b, nr, d });
            break :blk try sc.concat(&.{ cls, regs, patches }, 1);
        } else blk: {
            const cls = if (b == 1) self.cls_token else try sc.broadcast(self.cls_token, &.{ b, 1, d });
            const with_cls = try sc.concat(&.{ cls, patches }, 1);
            break :blk try sc.add(with_cls, self.pos_embed);
        };

        const n_taps: usize = c.num_taps;
        var captured: [MAX_TAPS]A = undefined;
        var captured_mask: [MAX_TAPS]bool = @splat(false);
        var keep_list: [MAX_TAPS + 2]A = undefined;

        for (self.layers, 0..) |*layer, i| {
            tokens = try self.layerForward(&sc, tokens, layer);
            if (n_taps > 0) {
                for (0..n_taps) |ti| {
                    if (c.tap_layers[ti] == i) {
                        captured[ti] = tokens;
                        captured_mask[ti] = true;
                    }
                }
            }
            if (c.eval_per_block) {
                var kn: usize = 0;
                keep_list[kn] = tokens;
                kn += 1;
                for (0..n_taps) |ti| {
                    if (captured_mask[ti]) {
                        keep_list[kn] = captured[ti];
                        kn += 1;
                    }
                }
                try mlx.check(mlx.mlx_array_eval(tokens));
                sc.releaseExcept(keep_list[0..kn]);
            }
        }

        if (n_taps > 0) {
            const n_reg: c_int = @intCast(c.num_register_tokens);
            const total_extra: c_int = 1 + n_reg;
            var tap_parts: [MAX_TAPS]A = undefined;
            for (0..n_taps) |ti| {
                if (!captured_mask[ti]) return error.InvalidConfig;
                const layer_out = captured[ti];
                var segs: [3]A = undefined;
                var ns: usize = 0;
                if (c.use_cls) {
                    segs[ns] = try sc.slice(layer_out, 1, 0, 1);
                    ns += 1;
                }
                if (c.use_registers and n_reg > 0) {
                    segs[ns] = try sc.slice(layer_out, 1, 1, total_extra);
                    ns += 1;
                }
                segs[ns] = try sc.slice(layer_out, 1, total_extra, total_extra + n_patches);
                ns += 1;
                tap_parts[ti] = if (ns > 1) try sc.concat(segs[0..ns], 1) else segs[0];
            }
            var out = if (n_taps > 1) try sc.concat(tap_parts[0..n_taps], -1) else tap_parts[0];
            if (c.normalize_concat_tokens) {
                out = try layerNormKeep(&sc, out, NONE, NONE, c.concat_ln_eps);
            }
            return sc.out(out);
        }

        if (c.apply_final_norm) {
            tokens = try layerNormKeep(&sc, tokens, self.norm_w.?, self.norm_b.?, c.ln_eps);
        }
        return sc.out(tokens);
    }

    /// Encode ImageNet-normalized NCHW pixels `[B, 3, H, W]` (Hunyuan3D compatibility helper).
    pub fn encodeNchw(self: *const Encoder, s: S, pixels_nchw: A) !A {
        var nhwc = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(nhwc);
        try mlx.check(mlx.mlx_transpose_axes(&nhwc, pixels_nchw, &[_]c_int{ 0, 2, 3, 1 }, 4, s));
        var cont = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cont);
        try mlx.check(mlx.mlx_contiguous(&cont, nhwc, false, s));
        return self.encode(s, cont);
    }

    fn layerForward(self: *const Encoder, sc: *Scope, x: A, layer: *const DinoLayer) !A {
        const c = self.cfg;
        const heads: c_int = @intCast(c.heads);
        const hd: c_int = @intCast(c.headDim());
        const d: c_int = @intCast(c.hidden);
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.headDim())));

        const n1 = try layerNormKeep(sc, x, layer.ln1_w, layer.ln1_b, c.ln_eps);
        const o = switch (layer.attn) {
            .split_qkv => |*a| blk: {
                const q = try sc.heads(try a.q.forward(sc, n1), heads, hd);
                const k = try sc.heads(try a.k.forward(sc, n1), heads, hd);
                const v = try sc.heads(try a.v.forward(sc, n1), heads, hd);
                const attn = try sc.sdpa(q, k, v, scale);
                break :blk try a.o.forward(sc, try sc.merge(attn));
            },
            .fused_qkv => |*a| blk: {
                const qkv = try a.qkv.forward(sc, n1);
                const q = try sc.heads(try sc.slice(qkv, 2, 0, d), heads, hd);
                const k = try sc.heads(try sc.slice(qkv, 2, d, d * 2), heads, hd);
                const v = try sc.heads(try sc.slice(qkv, 2, d * 2, d * 3), heads, hd);
                const attn = try sc.sdpa(q, k, v, scale);
                break :blk try a.o.forward(sc, try sc.merge(attn));
            },
        };
        const h1 = try sc.add(x, try sc.mul(o, layer.ls1));

        const n2 = try layerNormKeep(sc, h1, layer.ln2_w, layer.ln2_b, c.ln_eps);
        const f1 = try layer.fc1.forward(sc, n2);
        const g = try sc.keep(try graph_call(sc.s, gelu_blk.geluErf, .{f1}));
        const f2 = try layer.fc2.forward(sc, g);
        return sc.add(h1, try sc.mul(f2, layer.ls2));
    }
};

fn layerNormKeep(sc: *Scope, x: A, w: A, b: A, eps: f32) !A {
    const dt = mlx.mlx_array_dtype(x);
    const xf = if (w.ctx == null and dt != .float32) try sc.astype(x, .float32) else x;
    var o = mlx.mlx_array_new();
    const y = try sc.res(mlx.mlx_fast_layer_norm(&o, xf, w, b, eps, sc.s), &o);
    return asDtype(sc, y, dt);
}

// ── Tests ──

const testing = std.testing;

test "dinov2 split_qkv: fp16 forward shape and final affine norm" {
    const a = testing.allocator;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    var w = Weights.init(a);
    defer w.deinit();
    var sc = Scope.init(a, s);
    defer sc.deinit();

    const cfg = Cfg{
        .hidden = 8,
        .layers = 1,
        .heads = 2,
        .patch = 2,
        .image_size = 4,
        .act_dtype = .float16,
        .layout = .split_qkv,
        .apply_final_norm = true,
    };

    const ones = try sc.fromF32(&.{ 1, 1, 1, 1, 1, 1, 1, 1 }, &.{8});
    const zeros8 = try sc.zeros(&.{8}, .float32);
    const zeros32 = try sc.zeros(&.{32}, .float32);
    const eye_data = try a.alloc(f32, 8 * 8);
    defer a.free(eye_data);
    @memset(eye_data, 0);
    for (0..8) |i| eye_data[i * 8 + i] = 0.25;
    const w8 = try sc.fromF32(eye_data, &.{ 8, 8 });
    const pw_data = try a.alloc(f32, 8 * 3 * 2 * 2);
    defer a.free(pw_data);
    @memset(pw_data, 0.1);
    const fc1_data = try a.alloc(f32, 32 * 8);
    defer a.free(fc1_data);
    @memset(fc1_data, 0.02);
    const fc2_data = try a.alloc(f32, 8 * 32);
    defer a.free(fc2_data);
    @memset(fc2_data, 0.02);

    try w.put("cls_token", sc.out(try sc.zeros(&.{ 1, 1, 8 }, .float32)));
    try w.put("pos_embed", sc.out(try sc.zeros(&.{ 1, 5, 8 }, .float32)));
    try w.put("patch_embed.weight", sc.out(try sc.fromF32(pw_data, &.{ 8, 3, 2, 2 })));
    try w.put("patch_embed.bias", sc.out(zeros8));
    try w.put("layers.0.norm1.weight", sc.out(ones));
    try w.put("layers.0.norm1.bias", sc.out(zeros8));
    try w.put("layers.0.attn.q.weight", sc.out(w8));
    try w.put("layers.0.attn.k.weight", sc.out(w8));
    try w.put("layers.0.attn.v.weight", sc.out(w8));
    try w.put("layers.0.attn.out.weight", sc.out(w8));
    try w.put("layers.0.ls1", sc.out(ones));
    try w.put("layers.0.norm2.weight", sc.out(ones));
    try w.put("layers.0.norm2.bias", sc.out(zeros8));
    try w.put("layers.0.mlp.fc1.weight", sc.out(try sc.fromF32(fc1_data, &.{ 32, 8 })));
    try w.put("layers.0.mlp.fc1.bias", sc.out(zeros32));
    try w.put("layers.0.mlp.fc2.weight", sc.out(try sc.fromF32(fc2_data, &.{ 8, 32 })));
    try w.put("layers.0.mlp.fc2.bias", sc.out(zeros8));
    try w.put("layers.0.ls2", sc.out(ones));
    try w.put("norm.weight", sc.out(ones));
    try w.put("norm.bias", sc.out(zeros8));

    var enc = try Encoder.load(a, &w, cfg, s);
    defer enc.deinit();

    const img_data = try a.alloc(f32, 1 * 3 * 4 * 4);
    defer a.free(img_data);
    for (img_data, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 7)) * 0.1;
    const img = try sc.fromF32(img_data, &.{ 1, 3, 4, 4 });

    const out = try enc.encodeNchw(s, img);
    defer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_array_eval(out));
    try testing.expectEqual(mlx.mlx_dtype.float16, mlx.mlx_array_dtype(out));
    try testing.expectEqualSlices(c_int, &.{ 1, 5, 8 }, mlx.getShape(out));
}

test "dinov2 fused_qkv: fp32 registers, tap concat, non-affine LN, eval per block" {
    const a = testing.allocator;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    var w = Weights.init(a);
    defer w.deinit();
    var sc = Scope.init(a, s);
    defer sc.deinit();

    const cfg = Cfg{
        .hidden = 8,
        .layers = 2,
        .heads = 2,
        .patch = 2,
        .image_size = 4,
        .mlp_hidden = 16,
        .num_register_tokens = 2,
        .act_dtype = .float32,
        .layout = .fused_qkv,
        .apply_final_norm = false,
        .normalize_concat_tokens = true,
        .tap_layers = .{ 0, 1, 0, 0, 0, 0, 0, 0 },
        .num_taps = 2,
        .eval_per_block = true,
    };

    const ones = try sc.fromF32(&.{ 1, 1, 1, 1, 1, 1, 1, 1 }, &.{8});
    const zeros8 = try sc.zeros(&.{8}, .float32);
    const pw_data = try a.alloc(f32, 8 * 2 * 2 * 3);
    defer a.free(pw_data);
    for (pw_data, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i))) * 0.1;
    const pe_data = try a.alloc(f32, 5 * 8);
    defer a.free(pe_data);
    for (pe_data, 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i))) * 0.05;
    const qkv_data = try a.alloc(f32, 24 * 8);
    defer a.free(qkv_data);
    for (qkv_data, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.3) * 0.05;
    const o_data = try a.alloc(f32, 8 * 8);
    defer a.free(o_data);
    for (o_data, 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i)) * 0.2) * 0.05;
    const fc1_data = try a.alloc(f32, 16 * 8);
    defer a.free(fc1_data);
    for (fc1_data, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.17) * 0.05;
    const fc2_data = try a.alloc(f32, 8 * 16);
    defer a.free(fc2_data);
    for (fc2_data, 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i)) * 0.19) * 0.05;

    try w.put("patch_embed.proj.weight", sc.out(try sc.fromF32(pw_data, &.{ 8, 2, 2, 3 })));
    try w.put("patch_embed.proj.bias", sc.out(zeros8));
    try w.put("cls_token", sc.out(try sc.zeros(&.{ 1, 1, 8 }, .float32)));
    try w.put("register_tokens", sc.out(try sc.zeros(&.{ 1, 2, 8 }, .float32)));
    try w.put("pos_embed", sc.out(try sc.fromF32(pe_data, &.{ 1, 5, 8 })));
    for (0..2) |i| {
        var buf: [128]u8 = undefined;
        try w.put(try std.fmt.bufPrint(&buf, "blocks.{d}.norm1.weight", .{i}), sc.out(ones));
        try w.put(try std.fmt.bufPrint(&buf, "blocks.{d}.norm1.bias", .{i}), sc.out(zeros8));
        try w.put(try std.fmt.bufPrint(&buf, "blocks.{d}.attn.linear_qkv.weight", .{i}), sc.out(try sc.fromF32(qkv_data, &.{ 24, 8 })));
        try w.put(try std.fmt.bufPrint(&buf, "blocks.{d}.attn.linear_qkv.bias", .{i}), sc.out(try sc.zeros(&.{24}, .float32)));
        try w.put(try std.fmt.bufPrint(&buf, "blocks.{d}.attn.linear_out.weight", .{i}), sc.out(try sc.fromF32(o_data, &.{ 8, 8 })));
        try w.put(try std.fmt.bufPrint(&buf, "blocks.{d}.attn.linear_out.bias", .{i}), sc.out(zeros8));
        try w.put(try std.fmt.bufPrint(&buf, "blocks.{d}.ls1.gamma", .{i}), sc.out(ones));
        try w.put(try std.fmt.bufPrint(&buf, "blocks.{d}.norm2.weight", .{i}), sc.out(ones));
        try w.put(try std.fmt.bufPrint(&buf, "blocks.{d}.norm2.bias", .{i}), sc.out(zeros8));
        try w.put(try std.fmt.bufPrint(&buf, "blocks.{d}.mlp.fc1.weight", .{i}), sc.out(try sc.fromF32(fc1_data, &.{ 16, 8 })));
        try w.put(try std.fmt.bufPrint(&buf, "blocks.{d}.mlp.fc1.bias", .{i}), sc.out(try sc.zeros(&.{16}, .float32)));
        try w.put(try std.fmt.bufPrint(&buf, "blocks.{d}.mlp.fc2.weight", .{i}), sc.out(try sc.fromF32(fc2_data, &.{ 8, 16 })));
        try w.put(try std.fmt.bufPrint(&buf, "blocks.{d}.mlp.fc2.bias", .{i}), sc.out(zeros8));
        try w.put(try std.fmt.bufPrint(&buf, "blocks.{d}.ls2.gamma", .{i}), sc.out(ones));
    }

    var enc = try Encoder.load(a, &w, cfg, s);
    defer enc.deinit();

    const img_data = try a.alloc(f32, 1 * 4 * 4 * 3);
    defer a.free(img_data);
    for (img_data, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i))) * 0.5;
    const img = try sc.fromF32(img_data, &.{ 1, 4, 4, 3 });

    const out = try enc.encode(s, img);
    defer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_array_eval(out));
    try testing.expectEqual(mlx.mlx_dtype.float32, mlx.mlx_array_dtype(out));
    try testing.expectEqualSlices(c_int, &.{ 1, 7, 16 }, mlx.getShape(out));
    const data = mlx.mlx_array_data_float32(out) orelse return error.NoData;
    for (0 .. 7 * 16) |k| try testing.expect(std.math.isFinite(data[k]));
}
