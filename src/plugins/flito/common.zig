//! Shared MLX primitives for FLiTo (apple/FLiTo): Fourier & sinusoidal embeddings,
//! fp32-internal RMSNorm/LayerNorm, exact-erf & tanh GELU, DiT vs xformers SwiGLU,
//! self/cross attention layers, deterministic Gaussian noise, and eval-boundary helpers.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const scope_mod = @import("../../mlx/scope.zig");
const resident = @import("../../sdk/weights/resident.zig");
const modulate_blk = @import("../../sdk/blocks/dit/modulate.zig");
const ln_blk = @import("../../sdk/blocks/norms/layer_norm_f32.zig");
const gelu_blk = @import("../../sdk/blocks/mlp/gelu.zig");
const graph_call = @import("../../sdk/media/graph_call.zig").call;

pub const A = mlx.mlx_array;
pub const Stream = mlx.mlx_stream;
pub const Scope = scope_mod.Scope;
pub const Linear = scope_mod.Linear;
pub const Weights = resident.Weights;
pub const NONE = A{ .ctx = null };
pub const getW = scope_mod.getW;
pub const linear = scope_mod.linear;

pub const IMAGENET_MEAN = [3]f32{ 0.485, 0.456, 0.406 };
pub const IMAGENET_STD = [3]f32{ 0.229, 0.224, 0.225 };

/// Optional per-step progress/cancel callback. Returning `true` cancels generation.
pub const StepCallback = struct {
    ctx: ?*anyopaque = null,
    onStep: ?*const fn (ctx: ?*anyopaque, step: usize, total: usize) bool = null,

    pub fn report(self: StepCallback, step: usize, total: usize) bool {
        if (self.onStep) |f| return f(self.ctx, step, total);
        return false;
    }
};

pub fn asDtype(sc: *Scope, x: A, dt: mlx.mlx_dtype) !A {
    return if (mlx.mlx_array_dtype(x) == dt) x else sc.astype(x, dt);
}

pub fn asLike(sc: *Scope, x: A, like: A) !A {
    return asDtype(sc, x, mlx.mlx_array_dtype(like));
}

pub fn hasKey(w: *const Weights, comptime fmt: []const u8, args: anytype) bool {
    var buf: [200]u8 = undefined;
    const key = std.fmt.bufPrint(&buf, fmt, args) catch return false;
    return w.get(key) != null;
}

pub fn getOptW(w: *const Weights, comptime fmt: []const u8, args: anytype) ?A {
    var buf: [200]u8 = undefined;
    const key = std.fmt.bufPrint(&buf, fmt, args) catch return null;
    return w.get(key);
}

pub fn linearOpt(w: *const Weights, comptime fmt: []const u8, args: anytype, in_dim: u32) !?Linear {
    var buf: [200]u8 = undefined;
    const prefix = try std.fmt.bufPrint(&buf, fmt, args);
    var wbuf: [220]u8 = undefined;
    const wt = try std.fmt.bufPrint(&wbuf, "{s}.weight_t", .{prefix});
    var wbuf2: [220]u8 = undefined;
    const wk = try std.fmt.bufPrint(&wbuf2, "{s}.weight", .{prefix});
    if (w.w8.get(prefix) == null and w.get(wt) == null and w.get(wk) == null) return null;
    return try scope_mod.linear(w, "{s}", .{prefix}, in_dim);
}

/// Evaluate `target` and release every other array in `sc` to bound peak memory.
pub fn evalKeep(sc: *Scope, target: A) !void {
    try mlx.check(mlx.mlx_array_eval(target));
    sc.releaseExcept(&.{target});
}

/// `x * (1 + scale) + shift` (PixArt adaLN modulation).
pub const modulate = modulate_blk.modulateScope;

/// `mlx_fast_layer_norm` with optional affine weights (`ctx == null` disables them), f32 stats, output in `x`'s dtype.
pub const layerNorm32 = ln_blk.layerNorm32;

/// Exact erf-based GELU: `0.5 * x * (1 + erf(x / sqrt(2)))`.
/// Required by DINOv2 (tanh-GELU drifts across 24 ViT-L blocks).
pub fn exactGelu(sc: *Scope, x: A) !A {
    return sc.geluErf(x);
}

/// Tanh-approximated GELU delegating to `sdk/blocks/mlp/gelu.zig:geluTanh` with `x`'s dtype.
pub fn tanhGelu(sc: *Scope, x: A) !A {
    return sc.keep(try graph_call(sc.s, gelu_blk.geluTanh, .{ x, mlx.mlx_array_dtype(x), gelu_blk.SQRT_2_PI_LOW }));
}

/// RMSNorm with internal fp32 accumulation (matches `layers.py:RMSNorm`).
/// `x * rsqrt(mean(x^2) + eps) * weight`, cast back to `x`'s input dtype.
pub fn rmsNormFp32(sc: *Scope, x: A, weight: A, eps: f32) !A {
    const in_dt = mlx.mlx_array_dtype(x);
    const xf = try asDtype(sc, x, .float32);
    const wf = try asDtype(sc, weight, .float32);
    const normed = try sc.rms(xf, wf, eps);
    return asDtype(sc, normed, in_dt);
}

/// LayerNorm with internal fp32 accumulation, affine when `weight`/`bias` are non-null.
pub fn layerNorm(sc: *Scope, x: A, weight: ?A, bias: ?A, eps: f32) !A {
    const in_dt = mlx.mlx_array_dtype(x);
    const xf = try asDtype(sc, x, .float32);
    const wf = if (weight) |w| try asDtype(sc, w, .float32) else NONE;
    const bf = if (bias) |b| try asDtype(sc, b, .float32) else NONE;
    const normed = try sc.layerNorm(xf, wf, bf, eps);
    return asDtype(sc, normed, in_dt);
}

/// Non-affine LayerNorm over the last axis (`F.layer_norm(x, x.shape[-1:], eps=eps)`).
pub fn layerNormNonAffine(sc: *Scope, x: A, eps: f32) !A {
    return layerNorm(sc, x, null, null, eps);
}

/// DiT SwiGLU: `w2(silu(w1(x)) * w3(x))`.
pub fn ditSwiGlu(sc: *Scope, x: A, w1: *const Linear, w2: *const Linear, w3: *const Linear) !A {
    const g = try sc.silu(try w1.forward(sc, x));
    const v = try w3.forward(sc, x);
    return w2.forward(sc, try sc.mul(g, v));
}

/// xformers SwiGLU (LiTo decoders): `w3(silu(w1(x)) * w2(x))` with pre-split `w1`/`w2`.
pub fn xformersSwiGlu(sc: *Scope, x: A, w1: *const Linear, w2: *const Linear, w3: *const Linear) !A {
    const g = try sc.silu(try w1.forward(sc, x));
    const v = try w2.forward(sc, x);
    return w3.forward(sc, try sc.mul(g, v));
}

/// Sinusoidal / cosinusoidal positional encoding matching `layers.py:FourierEmbed`.
/// NO `pi` factor, output order `[input?, sin, cos]` in fp32 (then cast back to input dtype).
pub const FourierEmbed = struct {
    dim_pos: u32,
    include_input: bool,
    min_freq_log2: f32,
    max_freq_log2: f32,
    num_freqs: u32,
    log_sampling: bool,
    dim_out: u32,
    freq_bands: []f32,

    pub fn init(
        gpa: std.mem.Allocator,
        dim_pos: u32,
        include_input: bool,
        min_freq_log2: f32,
        max_freq_log2: f32,
        num_freqs: u32,
        log_sampling: bool,
    ) !FourierEmbed {
        const bands = try gpa.alloc(f32, num_freqs);
        const nf_f: f32 = if (num_freqs > 1) @floatFromInt(num_freqs - 1) else 1.0;
        const lo_lin = std.math.pow(f32, 2.0, min_freq_log2);
        const hi_lin = std.math.pow(f32, 2.0, max_freq_log2);
        for (bands, 0..) |*b, i| {
            const frac: f32 = if (num_freqs > 1) @as(f32, @floatFromInt(i)) / nf_f else 0.0;
            if (log_sampling) {
                const exp_val = min_freq_log2 + (max_freq_log2 - min_freq_log2) * frac;
                b.* = std.math.pow(f32, 2.0, exp_val);
            } else {
                b.* = lo_lin + (hi_lin - lo_lin) * frac;
            }
        }
        const dim_out = (if (include_input) dim_pos else 0) + dim_pos * num_freqs * 2;
        return .{
            .dim_pos = dim_pos,
            .include_input = include_input,
            .min_freq_log2 = min_freq_log2,
            .max_freq_log2 = max_freq_log2,
            .num_freqs = num_freqs,
            .log_sampling = log_sampling,
            .dim_out = dim_out,
            .freq_bands = bands,
        };
    }

    pub fn deinit(self: *FourierEmbed, gpa: std.mem.Allocator) void {
        gpa.free(self.freq_bands);
    }

    /// Encode `pos` of shape `(*batch, dim_pos)` -> `(*batch, dim_out)`.
    pub fn forward(self: *const FourierEmbed, sc: *Scope, pos: A) !A {
        const in_dt = mlx.mlx_array_dtype(pos);
        const pos_f = try asDtype(sc, pos, .float32);
        const sh = mlx.getShape(pos_f);
        if (sh.len < 1 or sh[sh.len - 1] != @as(c_int, @intCast(self.dim_pos))) {
            return error.InvalidShape;
        }

        // Expand pos to (*batch, dim_pos, 1) and multiply by freq_bands (num_freqs,).
        var exp_shape: [8]c_int = undefined;
        if (sh.len + 1 > exp_shape.len) return error.InvalidShape;
        @memcpy(exp_shape[0..sh.len], sh);
        exp_shape[sh.len] = 1;
        const pos_exp = try sc.reshape(pos_f, exp_shape[0 .. sh.len + 1]);
        const bands = try sc.fromF32(self.freq_bands, &.{@intCast(self.num_freqs)});
        const scaled = try sc.mul(pos_exp, bands);

        // Flatten last two dims to (*batch, dim_pos * num_freqs).
        var flat_shape: [8]c_int = undefined;
        @memcpy(flat_shape[0 .. sh.len - 1], sh[0 .. sh.len - 1]);
        flat_shape[sh.len - 1] = @intCast(self.dim_pos * self.num_freqs);
        const fs = flat_shape[0..sh.len];

        const sin_part = try sc.reshape(try sc.sin(scaled), fs);
        const cos_part = try sc.reshape(try sc.cos(scaled), fs);

        var out: A = undefined;
        if (self.include_input) {
            out = try sc.concat(&.{ pos_f, sin_part, cos_part }, -1);
        } else {
            out = try sc.concat(&.{ sin_part, cos_part }, -1);
        }
        return asDtype(sc, out, in_dt);
    }

    /// CPU helper encoding flat `[N, dim_pos]` f32 slice -> `[N, dim_out]` f32 slice.
    pub fn forwardCpu(self: *const FourierEmbed, gpa: std.mem.Allocator, pos: []const f32) ![]f32 {
        const dp: usize = self.dim_pos;
        const nf: usize = self.num_freqs;
        const d_out: usize = self.dim_out;
        const n = pos.len / dp;
        const out = try gpa.alloc(f32, n * d_out);
        for (0..n) |row| {
            var col: usize = 0;
            const p = pos[row * dp .. (row + 1) * dp];
            if (self.include_input) {
                @memcpy(out[row * d_out .. row * d_out + dp], p);
                col += dp;
            }
            for (0..dp) |d| {
                for (0..nf) |f| {
                    out[row * d_out + col + d * nf + f] = @sin(p[d] * self.freq_bands[f]);
                }
            }
            col += dp * nf;
            for (0..dp) |d| {
                for (0..nf) |f| {
                    out[row * d_out + col + d * nf + f] = @cos(p[d] * self.freq_bands[f]);
                }
            }
        }
        return out;
    }
};

/// Raw sinusoidal timestep embedding matching `layers.py:SinusoidalEmbedder.sinusoidal_embedding`.
/// Computes in fp32 with **`[cos, sin]`** order: `freqs[i] = exp(-log(max_period) * i / half)`.
pub fn sinusoidalEmbedding(
    sc: *Scope,
    t: A,
    freq_dim: u32,
    max_period: f32,
    opt_freqs: ?A,
) !A {
    const tf = try asDtype(sc, t, .float32);
    const sh = mlx.getShape(tf);
    const t_1d = if (sh.len == 2) try sc.reshape(tf, &.{sh[0]}) else tf;
    const b = mlx.getShape(t_1d)[0];
    const half = freq_dim / 2;

    const freqs = if (opt_freqs) |f|
        try asDtype(sc, f, .float32)
    else blk: {
        const f_buf = try sc.a.alloc(f32, half);
        defer sc.a.free(f_buf);
        const log_mp = @log(max_period);
        const half_f: f32 = @floatFromInt(half);
        for (f_buf, 0..) |*v, i| {
            v.* = @exp(-log_mp * @as(f32, @floatFromInt(i)) / half_f);
        }
        break :blk try sc.fromF32(f_buf, &.{@intCast(half)});
    };

    const t_col = try sc.reshape(t_1d, &.{ b, 1 });
    const f_row = try sc.reshape(freqs, &.{ 1, @intCast(half) });
    const args = try sc.mul(t_col, f_row);
    const cos_part = try sc.cos(args);
    const sin_part = try sc.sin(args);
    if (freq_dim % 2 == 1) {
        const pad = try sc.zeros(&.{ b, 1 }, .float32);
        return sc.concat(&.{ cos_part, sin_part, pad }, -1);
    }
    return sc.concat(&.{ cos_part, sin_part }, -1);
}

/// Timestep sinusoidal embedder + 2-layer SiLU MLP (`layers.py:SinusoidalEmbedder`).
pub const SinusoidalEmbedder = struct {
    hidden_size: u32,
    freq_dim: u32,
    max_period: f32 = 10000.0,
    freqs: ?A = null,
    mlp1: Linear,
    mlp2: Linear,

    pub fn load(
        w: *const Weights,
        comptime fmt: []const u8,
        args: anytype,
        hidden_size: u32,
        freq_dim: u32,
        max_period: f32,
    ) !SinusoidalEmbedder {
        var buf: [200]u8 = undefined;
        const p = try std.fmt.bufPrint(&buf, fmt, args);
        return .{
            .hidden_size = hidden_size,
            .freq_dim = freq_dim,
            .max_period = max_period,
            .freqs = getOptW(w, "{s}.freqs", .{p}),
            .mlp1 = try linear(w, "{s}.mlp_linear1", .{p}, freq_dim),
            .mlp2 = try linear(w, "{s}.mlp_linear2", .{p}, hidden_size),
        };
    }

    pub fn forward(self: *const SinusoidalEmbedder, sc: *Scope, t: A) !A {
        const t_freq = try sinusoidalEmbedding(sc, t, self.freq_dim, self.max_period, self.freqs);
        const target_dt = if (self.mlp1.w.ctx != null) mlx.mlx_array_dtype(self.mlp1.w) else mlx.mlx_array_dtype(t);
        const cast_in = try asDtype(sc, t_freq, target_dt);
        const h = try sc.silu(try self.mlp1.forward(sc, cast_in));
        return self.mlp2.forward(sc, h);
    }
};

/// Two-layer MLP with exact-erf or tanh-approximated GELU.
pub const Mlp = struct {
    fc1: Linear,
    fc2: Linear,
    exact_gelu: bool = false,

    pub fn load(
        w: *const Weights,
        comptime fmt: []const u8,
        args: anytype,
        in_features: u32,
        hidden_features: u32,
        exact_gelu: bool,
    ) !Mlp {
        var buf: [200]u8 = undefined;
        const p = try std.fmt.bufPrint(&buf, fmt, args);
        return .{
            .fc1 = try linear(w, "{s}.fc1", .{p}, in_features),
            .fc2 = try linear(w, "{s}.fc2", .{p}, hidden_features),
            .exact_gelu = exact_gelu,
        };
    }

    pub fn forward(self: *const Mlp, sc: *Scope, x: A) !A {
        const h = try self.fc1.forward(sc, x);
        const a = if (self.exact_gelu) try exactGelu(sc, h) else try tanhGelu(sc, h);
        return self.fc2.forward(sc, a);
    }
};

/// DiT `SwiGLUFeedForward`: `w2(silu(w1(x)) * w3(x))`.
pub const DitSwiGlu = struct {
    w1: Linear,
    w2: Linear,
    w3: Linear,

    pub fn load(w: *const Weights, comptime fmt: []const u8, args: anytype, dim: u32, hidden_dim: u32) !DitSwiGlu {
        var buf: [200]u8 = undefined;
        const p = try std.fmt.bufPrint(&buf, fmt, args);
        return .{
            .w1 = try linear(w, "{s}.w1", .{p}, dim),
            .w2 = try linear(w, "{s}.w2", .{p}, hidden_dim),
            .w3 = try linear(w, "{s}.w3", .{p}, dim),
        };
    }

    pub fn forward(self: *const DitSwiGlu, sc: *Scope, x: A) !A {
        return ditSwiGlu(sc, x, &self.w1, &self.w2, &self.w3);
    }
};

/// xformers `SwiGLU` for LiTo decoders: `w3(silu(w1(x)) * w2(x))` with pre-split `w1`/`w2`.
pub const XformersSwiGlu = struct {
    w1: Linear,
    w2: Linear,
    w3: Linear,

    pub fn load(w: *const Weights, comptime fmt: []const u8, args: anytype, dim: u32, hidden_dim: u32) !XformersSwiGlu {
        var buf: [200]u8 = undefined;
        const p = try std.fmt.bufPrint(&buf, fmt, args);
        return .{
            .w1 = try linear(w, "{s}.w1", .{p}, dim),
            .w2 = try linear(w, "{s}.w2", .{p}, dim),
            .w3 = try linear(w, "{s}.w3", .{p}, hidden_dim),
        };
    }

    pub fn forward(self: *const XformersSwiGlu, sc: *Scope, x: A) !A {
        return xformersSwiGlu(sc, x, &self.w1, &self.w2, &self.w3);
    }
};

/// Compute `SwiGLUFeedForward` hidden dim matching `layers.py:497-498`.
pub fn ditSwiGluHidden(dim: u32, mlp_ratio: f32, multiple_of: u32) u32 {
    const base_h: u32 = @intFromFloat(@as(f64, @floatFromInt(dim)) * @as(f64, mlp_ratio));
    const scaled: u32 = (2 * base_h) / 3;
    return multiple_of * ((scaled + multiple_of - 1) / multiple_of);
}

/// Multi-head self-attention (`layers.py:SelfAttentionLayer`) with optional QK RMSNorm.
pub const SelfAttn = struct {
    linear_qkv: Linear,
    linear_out: Linear,
    rmsnorm_q: ?A,
    rmsnorm_k: ?A,
    num_heads: u32,
    dim_qkv: u32,
    rms_eps: f32 = 1e-8,

    pub fn load(
        w: *const Weights,
        comptime fmt: []const u8,
        args: anytype,
        dim_in: u32,
        dim_qkv: u32,
        num_heads: u32,
        use_rmsnorm: bool,
    ) !SelfAttn {
        var buf: [200]u8 = undefined;
        const p = try std.fmt.bufPrint(&buf, fmt, args);
        return .{
            .linear_qkv = try linear(w, "{s}.linear_qkv", .{p}, dim_in),
            .linear_out = try linear(w, "{s}.linear_out", .{p}, dim_qkv),
            .rmsnorm_q = if (use_rmsnorm) try getW(w, "{s}.rmsnorm_q.scale", .{p}) else null,
            .rmsnorm_k = if (use_rmsnorm) try getW(w, "{s}.rmsnorm_k.scale", .{p}) else null,
            .num_heads = num_heads,
            .dim_qkv = dim_qkv,
        };
    }

    pub fn forward(self: *const SelfAttn, sc: *Scope, x: A) !A {
        const sh = mlx.getShape(x);
        const b = sh[0];
        const n = sh[1];
        const h: c_int = @intCast(self.num_heads);
        const d_qkv: c_int = @intCast(self.dim_qkv);
        const dh: c_int = @divExact(d_qkv, h);

        const qkv = try self.linear_qkv.forward(sc, x);
        var q = try sc.slice(qkv, 2, 0, d_qkv);
        var k = try sc.slice(qkv, 2, d_qkv, 2 * d_qkv);
        const v = try sc.slice(qkv, 2, 2 * d_qkv, 3 * d_qkv);

        if (self.rmsnorm_q) |rq| q = try rmsNormFp32(sc, q, rq, self.rms_eps);
        if (self.rmsnorm_k) |rk| k = try rmsNormFp32(sc, k, rk, self.rms_eps);

        const qh = try sc.transpose(try sc.reshape(q, &.{ b, n, h, dh }), &.{ 0, 2, 1, 3 });
        const kh = try sc.transpose(try sc.reshape(k, &.{ b, n, h, dh }), &.{ 0, 2, 1, 3 });
        const vh = try sc.transpose(try sc.reshape(v, &.{ b, n, h, dh }), &.{ 0, 2, 1, 3 });

        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(dh)));
        const attn_out = try sc.sdpa(qh, kh, vh, scale);
        const merged = try sc.reshape(try sc.transpose(attn_out, &.{ 0, 2, 1, 3 }), &.{ b, n, d_qkv });
        return self.linear_out.forward(sc, merged);
    }
};

/// Multi-head cross-attention with pre-LayerNorm (`eps=1e-5`) and optional QK RMSNorm (`eps=1e-8`).
/// Matches `layers.py:CrossAttentionLayer`.
pub const CrossAttn = struct {
    layernorm_q_w: A,
    layernorm_q_b: A,
    layernorm_kv_w: A,
    layernorm_kv_b: A,
    linear_q: Linear,
    linear_kv: Linear,
    linear_out: Linear,
    rmsnorm_q: ?A,
    rmsnorm_k: ?A,
    num_heads: u32,
    dim_qkv: u32,
    ln_eps: f32 = 1e-5,
    rms_eps: f32 = 1e-8,

    pub fn load(
        w: *const Weights,
        comptime fmt: []const u8,
        args: anytype,
        dim_q: u32,
        dim_kv: u32,
        dim_qkv: u32,
        num_heads: u32,
        use_rmsnorm: bool,
    ) !CrossAttn {
        var buf: [200]u8 = undefined;
        const p = try std.fmt.bufPrint(&buf, fmt, args);
        return .{
            .layernorm_q_w = try getW(w, "{s}.layernorm_q.weight", .{p}),
            .layernorm_q_b = try getW(w, "{s}.layernorm_q.bias", .{p}),
            .layernorm_kv_w = try getW(w, "{s}.layernorm_kv.weight", .{p}),
            .layernorm_kv_b = try getW(w, "{s}.layernorm_kv.bias", .{p}),
            .linear_q = try linear(w, "{s}.linear_q", .{p}, dim_q),
            .linear_kv = try linear(w, "{s}.linear_kv", .{p}, dim_kv),
            .linear_out = try linear(w, "{s}.linear_out", .{p}, dim_qkv),
            .rmsnorm_q = if (use_rmsnorm) try getW(w, "{s}.rmsnorm_q.scale", .{p}) else null,
            .rmsnorm_k = if (use_rmsnorm) try getW(w, "{s}.rmsnorm_k.scale", .{p}) else null,
            .num_heads = num_heads,
            .dim_qkv = dim_qkv,
        };
    }

    pub fn forward(self: *const CrossAttn, sc: *Scope, query: A, key_value: A) !A {
        const q_sh = mlx.getShape(query);
        const kv_sh = mlx.getShape(key_value);
        const b = q_sh[0];
        const n = q_sh[1];
        const m = kv_sh[1];
        const h: c_int = @intCast(self.num_heads);
        const d_qkv: c_int = @intCast(self.dim_qkv);
        const dh: c_int = @divExact(d_qkv, h);

        const q_n = try layerNorm(sc, query, self.layernorm_q_w, self.layernorm_q_b, self.ln_eps);
        const kv_n = try layerNorm(sc, key_value, self.layernorm_kv_w, self.layernorm_kv_b, self.ln_eps);

        var q = try self.linear_q.forward(sc, q_n);
        const kv = try self.linear_kv.forward(sc, kv_n);
        var k = try sc.slice(kv, 2, 0, d_qkv);
        const v = try sc.slice(kv, 2, d_qkv, 2 * d_qkv);

        if (self.rmsnorm_q) |rq| q = try rmsNormFp32(sc, q, rq, self.rms_eps);
        if (self.rmsnorm_k) |rk| k = try rmsNormFp32(sc, k, rk, self.rms_eps);

        const qh = try sc.transpose(try sc.reshape(q, &.{ b, n, h, dh }), &.{ 0, 2, 1, 3 });
        const kh = try sc.transpose(try sc.reshape(k, &.{ b, m, h, dh }), &.{ 0, 2, 1, 3 });
        const vh = try sc.transpose(try sc.reshape(v, &.{ b, m, h, dh }), &.{ 0, 2, 1, 3 });

        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(dh)));
        const attn_out = try sc.sdpa(qh, kh, vh, scale);
        const merged = try sc.reshape(try sc.transpose(attn_out, &.{ 0, 2, 1, 3 }), &.{ b, n, d_qkv });
        return self.linear_out.forward(sc, merged);
    }
};

/// Deterministic standard-normal noise `N(0, I)` in fp32 via Box-Muller + SplitMix64.
pub fn gaussianNoise(gpa: std.mem.Allocator, count: usize, seed: u64) ![]f32 {
    const out = try gpa.alloc(f32, count);
    var rng = std.Random.SplitMix64.init(seed);
    var i: usize = 0;
    while (i < count) : (i += 2) {
        const u1_raw: f64 = @as(f64, @floatFromInt(rng.next() >> 11)) / @as(f64, 1 << 53);
        const u2_raw: f64 = @as(f64, @floatFromInt(rng.next() >> 11)) / @as(f64, 1 << 53);
        const u1_clamped = @max(u1_raw, 1e-12);
        const r = @sqrt(-2.0 * @log(u1_clamped));
        const theta = 2.0 * std.math.pi * u2_raw;
        out[i] = @floatCast(r * @cos(theta));
        if (i + 1 < count) {
            out[i + 1] = @floatCast(r * @sin(theta));
        }
    }
    return out;
}

/// Deterministic `N(0, I)` fp32 MLX array of the requested shape.
pub fn gaussianNoiseArray(sc: *Scope, shape: []const c_int, seed: u64) !A {
    var count: usize = 1;
    for (shape) |d| count *= @intCast(d);
    const buf = try gaussianNoise(sc.a, count, seed);
    defer sc.a.free(buf);
    return sc.fromF32(buf, shape);
}

// ── tests ──

const testing = std.testing;

test "flito common: FourierEmbed matches [sin, cos] with no pi factor" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(testing.allocator, s);
    defer sc.deinit();

    var fe = try FourierEmbed.init(testing.allocator, 1, false, 0.0, 2.0, 3, true);
    defer fe.deinit(testing.allocator);
    try testing.expectEqual(@as(u32, 6), fe.dim_out);

    const pos = try sc.fromF32(&.{0.5}, &.{ 1, 1 });
    const out = try fe.forward(&sc, pos);
    try mlx.check(mlx.mlx_array_eval(out));
    try testing.expectEqualSlices(c_int, &.{ 1, 6 }, mlx.getShape(out));
    const data = mlx.mlx_array_data_float32(out) orelse return error.NoData;
    const bands = [_]f32{ 1.0, 2.0, 4.0 };
    for (bands, 0..) |b, i| {
        try testing.expectApproxEqAbs(@sin(0.5 * b), data[i], 1e-5);
        try testing.expectApproxEqAbs(@cos(0.5 * b), data[3 + i], 1e-5);
    }

    const cpu_out = try fe.forwardCpu(testing.allocator, &.{0.5});
    defer testing.allocator.free(cpu_out);
    for (0..6) |i| try testing.expectApproxEqAbs(data[i], cpu_out[i], 1e-6);
}

test "flito common: SinusoidalEmbedder matches [cos, sin] order" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(testing.allocator, s);
    defer sc.deinit();

    const t = try sc.fromF32(&.{0.25}, &.{1});
    const out = try sinusoidalEmbedding(&sc, t, 8, 10000.0, null);
    try mlx.check(mlx.mlx_array_eval(out));
    try testing.expectEqualSlices(c_int, &.{ 1, 8 }, mlx.getShape(out));
    const data = mlx.mlx_array_data_float32(out) orelse return error.NoData;
    // freq[0] = 1.0 => cos(0.25), sin(0.25)
    try testing.expectApproxEqAbs(@cos(@as(f32, 0.25)), data[0], 1e-5);
    try testing.expectApproxEqAbs(@sin(@as(f32, 0.25)), data[4], 1e-5);
}

test "flito common: exact GELU differs from tanh GELU in expected precision band" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(testing.allocator, s);
    defer sc.deinit();

    const vals = [_]f32{ -1.5, -0.5, 0.0, 0.75, 1.5 };
    const x = try sc.fromF32(&vals, &.{5});
    const ge = try exactGelu(&sc, x);
    const gt = try tanhGelu(&sc, x);
    try mlx.check(mlx.mlx_array_eval(ge));
    try mlx.check(mlx.mlx_array_eval(gt));
    const de = mlx.mlx_array_data_float32(ge) orelse return error.NoData;
    const dt = mlx.mlx_array_data_float32(gt) orelse return error.NoData;
    for (vals, 0..) |v, i| {
        const c_erf = @extern(*const fn (f32) callconv(.c) f32, .{ .name = "erff" });
        const want = 0.5 * v * (1.0 + c_erf(v * std.math.sqrt1_2));
        try testing.expectApproxEqAbs(want, de[i], 1e-5);
        try testing.expect(@abs(de[i] - dt[i]) < 1e-3);
    }
    try testing.expect(@abs(de[3] - dt[3]) > 1e-5);
}

test "flito common: gaussianNoise is deterministic and approximately standard normal" {
    const a = try gaussianNoise(testing.allocator, 4096, 42);
    defer testing.allocator.free(a);
    const b = try gaussianNoise(testing.allocator, 4096, 42);
    defer testing.allocator.free(b);
    try testing.expectEqualSlices(f32, a, b);

    var sum: f64 = 0;
    var sum_sq: f64 = 0;
    for (a) |v| {
        try testing.expect(std.math.isFinite(v));
        sum += v;
        sum_sq += @as(f64, v) * @as(f64, v);
    }
    const mean = sum / 4096.0;
    const var_val = sum_sq / 4096.0 - mean * mean;
    try testing.expect(@abs(mean) < 0.08);
    try testing.expect(@abs(var_val - 1.0) < 0.1);
}
