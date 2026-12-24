//! DSpine2 draft forward: one call proposes the 7 tokens following an anchor
//! token for a batch of `c` requests (`[anchor, y_0..y_6]` is the verify block).
//!
//! Mirrors `dspine2-mlx`'s `drafter.py` (the plain-MLX reading of
//! `Tencent/DSpine`, BF16 path): bf16 storage, fp32 reductions, greedy mode.
//!
//! Inputs come from the target (mlx-serve's `qwen4_exp` plugin):
//!  - `anc_tok` [c] the anchor/bonus token, `anc_pos` [c] its absolute RoPE
//!    position (the number of committed tokens + M-RoPE delta),
//!  - `valid_prev` [c] whether the request has any committed prefix,
//!  - `h_prev` [c,H] the target's final-norm hidden (lm_head input) at the
//!    last committed token `a-1`, `aux_prev` [c,5,H] the five target mixer
//!    inputs (layers 20,24,28,32,36) at the same row,
//!  - per draft layer `l` the target QSA KV rows (`qsa_k`/`qsa_v` pools
//!    `[slots,2,256]` bf16 at layers 23,27,31,35,39) plus the selected slot
//!    lists `qsa_sel` [c,2048] and counts `qsa_cnt` [c],
//!  - the target GDN recurrent states at layers 34,38 (`gdn_ssm` two pools
//!    `[slots,32,128,128]`, `gdn_slot` [c]) and the three boundary mixer
//!    inputs `gdn_bnd_x` [c,3,H] with validity `gdn_bnd_valid` [c,3],
//!  - the target embedding and LM-head tables (`emb`, `lm_head` `[V,H]` bf16).
//!
//! Everything stays lazy in one MLX graph; the caller evaluates the returned
//! `tokens` `[c,7]` int32.

const std = @import("std");
const mlx = @import("../../../../mlx/ffi.zig");
const config_mod = @import("config.zig");
const weights_mod = @import("weights.zig");

const A = mlx.mlx_array;
const S = mlx.mlx_stream;
const Pack = weights_mod.Pack;
const model_mod = @import("../../../../sdk/config/model.zig");

const H: c_int = 2048;
const NH: c_int = 16;
const NKV: c_int = 2;
const HD: c_int = 256;
const QSD: c_int = 4096; // NH * HD
const KVD: c_int = 512; // NKV * HD
const G_NH: c_int = 8; // NH / NKV
const I_MLP: c_int = 6144;
const SLOTS: c_int = 7;
const SRC: c_int = 6; // slots read by the bridge read branch
const NSP: c_int = 8; // spine heads
const SPD: c_int = 512; // spine dim
const SPHD: c_int = 64;
const G_HV: c_int = 32;
const G_HK: c_int = 16;
const G_D: c_int = 128;
const G_KDIM: c_int = 2048;
const G_VDIM: c_int = 4096;
const TAIL_NH: c_int = 16;
const TAIL_HD: c_int = 128;
const K_SEL: c_int = 2048;
const K_CAND: c_int = 1024;
const EPS: f32 = 1e-6;

pub const Inputs = struct {
    anc_tok: A,
    anc_pos: A,
    valid_prev: A,
    h_prev: A,
    aux_prev: A,
    qsa_k: [5]A,
    qsa_v: [5]A,
    qsa_sel: [5]A,
    qsa_cnt: [5]A,
    gdn_ssm: [2]A,
    gdn_slot: A,
    gdn_bnd_x: [2]A,
    gdn_bnd_valid: A,
    emb: A,
    lm_head: A,
    c: c_int,
};

pub const Outputs = struct {
    /// Drafted tokens `y_0..y_6`, shape `[c,7]` int32 (lazy; evaluate before reading).
    tokens: A,
    /// Final-normed hidden state after layer 4, `[c,7,H]` bf16 (diagnostics).
    h_raw: A,
    /// Pass-1 shortlist per step, `[c,7,1024]` int32 (diagnostics).
    cand: A,
    /// Number of MLX ops (≈ kernels) emitted: total, and up to the end of the
    /// 5-layer backbone (diagnostics for the launch-bound analysis).
    n_ops: usize = 0,
    n_ops_backbone: usize = 0,
};

// ── operation helpers: every intermediate is kept in `Ops` and freed together ──

const Ops = struct {
    a: std.mem.Allocator,
    s: S,
    items: std.ArrayList(A) = .empty,
    n_ops: usize = 0,
    // Lazy in-graph constants shared by every layer/step of one draft call
    // (one kernel each instead of one per caller).
    z16: ?A = null,
    z32: ?A = null,
    cm7: ?A = null,
    ar2048: ?A = null,
    gdn_strict: ?A = null,
    gdn_eyeB: ?A = null,

    fn init(a: std.mem.Allocator, s: S) Ops {
        return .{ .a = a, .s = s };
    }
    fn deinit(self: *Ops) void {
        for (self.items.items) |x| _ = mlx.mlx_array_free(x);
        self.items.deinit(self.a);
        self.items = .empty;
    }
    fn keep(self: *Ops, x: A) !A {
        self.items.append(self.a, x) catch |e| {
            _ = mlx.mlx_array_free(x);
            return e;
        };
        return x;
    }
    fn res(self: *Ops, rc: c_int, o: *A) !A {
        if (rc != 0) return error.MlxError;
        self.n_ops += 1;
        return self.keep(o.*);
    }

    // binary
    fn add(self: *Ops, x: A, y: A) !A {
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_add(&o, x, y, self.s), &o);
    }
    fn sub(self: *Ops, x: A, y: A) !A {
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_subtract(&o, x, y, self.s), &o);
    }
    fn mul(self: *Ops, x: A, y: A) !A {
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_multiply(&o, x, y, self.s), &o);
    }
    fn div(self: *Ops, x: A, y: A) !A {
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_divide(&o, x, y, self.s), &o);
    }
    fn maximum(self: *Ops, x: A, y: A) !A {
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_maximum(&o, x, y, self.s), &o);
    }
    fn minimum(self: *Ops, x: A, y: A) !A {
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_minimum(&o, x, y, self.s), &o);
    }
    fn matmul(self: *Ops, x: A, y: A) !A {
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_matmul(&o, x, y, self.s), &o);
    }
    fn logaddexp(self: *Ops, x: A, y: A) !A {
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_logaddexp(&o, x, y, self.s), &o);
    }
    fn where(self: *Ops, cond: A, x: A, y: A) !A {
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_where(&o, cond, x, y, self.s), &o);
    }
    fn less(self: *Ops, x: A, y: A) !A {
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_less(&o, x, y, self.s), &o);
    }
    fn greaterEqual(self: *Ops, x: A, y: A) !A {
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_greater_equal(&o, x, y, self.s), &o);
    }
    fn logicalAnd(self: *Ops, x: A, y: A) !A {
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_logical_and(&o, x, y, self.s), &o);
    }

    // unary
    fn neg(self: *Ops, x: A) !A {
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_negative(&o, x, self.s), &o);
    }
    fn exp(self: *Ops, x: A) !A {
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_exp(&o, x, self.s), &o);
    }
    fn log(self: *Ops, x: A) !A {
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_log(&o, x, self.s), &o);
    }
    fn log1p(self: *Ops, x: A) !A {
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_log1p(&o, x, self.s), &o);
    }
    fn sqrt(self: *Ops, x: A) !A {
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_sqrt(&o, x, self.s), &o);
    }
    fn rsqrt(self: *Ops, x: A) !A {
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_rsqrt(&o, x, self.s), &o);
    }
    fn sigmoid(self: *Ops, x: A) !A {
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_sigmoid(&o, x, self.s), &o);
    }
    fn tanh(self: *Ops, x: A) !A {
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_tanh(&o, x, self.s), &o);
    }
    fn square(self: *Ops, x: A) !A {
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_square(&o, x, self.s), &o);
    }
    fn cos(self: *Ops, x: A) !A {
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_cos(&o, x, self.s), &o);
    }
    fn sin(self: *Ops, x: A) !A {
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_sin(&o, x, self.s), &o);
    }

    fn astype(self: *Ops, x: A, dt: mlx.mlx_dtype) !A {
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_astype(&o, x, dt, self.s), &o);
    }
    fn reshape(self: *Ops, x: A, shape: []const c_int) !A {
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_reshape(&o, x, shape.ptr, shape.len, self.s), &o);
    }
    fn transpose(self: *Ops, x: A, axes: []const c_int) !A {
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_transpose_axes(&o, x, axes.ptr, axes.len, self.s), &o);
    }
    fn swap(self: *Ops, x: A, a1: c_int, a2: c_int) !A {
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_swapaxes(&o, x, a1, a2, self.s), &o);
    }
    fn expand(self: *Ops, x: A, axis: c_int) !A {
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_expand_dims(&o, x, axis, self.s), &o);
    }
    fn concat(self: *Ops, xs: []const A, axis: c_int) !A {
        const v = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(v);
        for (xs) |x| _ = mlx.mlx_vector_array_append_value(v, x);
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_concatenate_axis(&o, v, axis, self.s), &o);
    }
    fn stack(self: *Ops, xs: []const A, axis: c_int) !A {
        const v = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(v);
        for (xs) |x| _ = mlx.mlx_vector_array_append_value(v, x);
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_stack_axis(&o, v, axis, self.s), &o);
    }
    fn sliceAxis(self: *Ops, x: A, axis: usize, start: c_int, stop: c_int) !A {
        const sh = mlx.getShape(x);
        std.debug.assert(sh.len <= 8);
        var lo = [8]c_int{ 0, 0, 0, 0, 0, 0, 0, 0 };
        var hi = [8]c_int{ 0, 0, 0, 0, 0, 0, 0, 0 };
        const st = [8]c_int{ 1, 1, 1, 1, 1, 1, 1, 1 };
        for (0..sh.len) |i| hi[i] = sh[i];
        lo[axis] = if (start < 0) sh[axis] + start else start;
        hi[axis] = if (stop < 0) sh[axis] + stop else stop;
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_slice(&o, x, &lo, sh.len, &hi, sh.len, &st, sh.len, self.s), &o);
    }
    fn take0(self: *Ops, table: A, ids: A) !A {
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_take_axis(&o, table, ids, 0, self.s), &o);
    }
    fn takeAlong(self: *Ops, x: A, idx: A, axis: c_int) !A {
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_take_along_axis(&o, x, idx, axis, self.s), &o);
    }
    fn argpartition(self: *Ops, x: A, kth: c_int, axis: c_int) !A {
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_argpartition_axis(&o, x, kth, axis, self.s), &o);
    }
    fn argmax(self: *Ops, x: A, axis: c_int, keepdims: bool) !A {
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_argmax_axis(&o, x, axis, keepdims, self.s), &o);
    }
    fn softmax(self: *Ops, x: A, axis: c_int) !A {
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_softmax_axis(&o, x, axis, true, self.s), &o);
    }
    fn sumAxis(self: *Ops, x: A, axis: c_int, keepdims: bool) !A {
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_sum_axis(&o, x, axis, keepdims, self.s), &o);
    }
    fn meanAxis(self: *Ops, x: A, axis: c_int, keepdims: bool) !A {
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_mean_axis(&o, x, axis, keepdims, self.s), &o);
    }
    fn maxAxis(self: *Ops, x: A, axis: c_int, keepdims: bool) !A {
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_max_axis(&o, x, axis, keepdims, self.s), &o);
    }
    fn logsumexp(self: *Ops, x: A, axis: c_int, keepdims: bool) !A {
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_logsumexp_axis(&o, x, axis, keepdims, self.s), &o);
    }
    fn arange(self: *Ops, start: f64, stop: f64, step: f64, dt: mlx.mlx_dtype) !A {
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_arange(&o, start, stop, step, dt, self.s), &o);
    }
    fn zeros(self: *Ops, shape: []const c_int, dt: mlx.mlx_dtype) !A {
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_zeros(&o, shape.ptr, shape.len, dt, self.s), &o);
    }
    fn ones(self: *Ops, shape: []const c_int, dt: mlx.mlx_dtype) !A {
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_ones(&o, shape.ptr, shape.len, dt, self.s), &o);
    }

    // scalars (created, used, freed at once)
    fn sfloat(v: f32) A {
        return mlx.mlx_array_new_float(v);
    }
    fn addConst(self: *Ops, x: A, v: f32) !A {
        const c = sfloat(v);
        defer _ = mlx.mlx_array_free(c);
        return self.add(x, c);
    }
    fn mulConst(self: *Ops, x: A, v: f32) !A {
        const c = sfloat(v);
        defer _ = mlx.mlx_array_free(c);
        return self.mul(x, c);
    }
    fn maxWithConst(self: *Ops, x: A, v: f32) !A {
        const c = sfloat(v);
        defer _ = mlx.mlx_array_free(c);
        return self.maximum(x, c);
    }
    fn lessConst(self: *Ops, x: A, v: f32) !A {
        const c = sfloat(v);
        defer _ = mlx.mlx_array_free(c);
        return self.less(x, c);
    }
    fn greaterConst(self: *Ops, x: A, v: f32) !A {
        const c = sfloat(v);
        defer _ = mlx.mlx_array_free(c);
        return self.greater(x, c);
    }
    fn minWithConst(self: *Ops, x: A, v: f32) !A {
        const c = sfloat(v);
        defer _ = mlx.mlx_array_free(c);
        return self.minimum(x, c);
    }
    fn maxInt(self: *Ops, x: A, v: c_int) !A {
        const c = mlx.mlx_array_new_int(v);
        defer _ = mlx.mlx_array_free(c);
        return self.maximum(x, c);
    }
    fn greaterInt(self: *Ops, x: A, v: c_int) !A {
        const c = mlx.mlx_array_new_int(v);
        defer _ = mlx.mlx_array_free(c);
        return self.greater(x, c);
    }
    fn greaterEqualInt(self: *Ops, x: A, v: c_int) !A {
        const c = mlx.mlx_array_new_int(v);
        defer _ = mlx.mlx_array_free(c);
        return self.greaterEqual(x, c);
    }
    fn whereConst(self: *Ops, cond: A, x: A, v: f32) !A {
        const c = sfloat(v);
        defer _ = mlx.mlx_array_free(c);
        return self.where(cond, x, c);
    }
    /// A 0-dim zero scalar of `dt` (host-created, no kernel; cached per call).
    fn zeroOf(self: *Ops, dt: mlx.mlx_dtype) ?A {
        if (dt == .bfloat16) {
            if (self.z16 == null) {
                const bits = [_]u16{0};
                const z = mlx.mlx_array_new_data(&bits, &[_]c_int{}, 0, .bfloat16);
                if (z.ctx == null) return null;
                self.items.append(self.a, z) catch {
                    _ = mlx.mlx_array_free(z);
                    return null;
                };
                self.z16 = z;
            }
            return self.z16;
        }
        if (dt == .float32) {
            if (self.z32 == null) {
                const z = mlx.mlx_array_new_float(0.0);
                if (z.ctx == null) return null;
                self.items.append(self.a, z) catch {
                    _ = mlx.mlx_array_free(z);
                    return null;
                };
                self.z32 = z;
            }
            return self.z32;
        }
        return null;
    }
    fn whereZero(self: *Ops, cond: A, x: A) !A {
        const dt = mlx.mlx_array_dtype(x);
        // a typed zero keeps x's dtype through where (a bare f32 scalar promotes bf16 to f32)
        if (self.zeroOf(dt)) |z| return self.where(cond, x, z);
        const z = try self.astype(try self.mulConst(x, 0.0), dt);
        return self.where(cond, x, z);
    }
    fn greater(self: *Ops, x: A, y: A) !A {
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_greater(&o, x, y, self.s), &o);
    }
    fn equal(self: *Ops, x: A, y: A) !A {
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_equal(&o, x, y, self.s), &o);
    }
    fn cumulativeSum(self: *Ops, x: A, axis: c_int) !A {
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_cumsum_axis(&o, x, axis, false, true, mlx.mlx_optional_dtype.none(), self.s), &o);
    }
    fn repeatAxis(self: *Ops, x: A, repeats: c_int, axis: c_int) !A {
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_repeat_axis(&o, x, repeats, axis, self.s), &o);
    }
    fn einsum(self: *Ops, subscript: [:0]const u8, xs: []const A) !A {
        const v = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(v);
        for (xs) |x| _ = mlx.mlx_vector_array_append_value(v, x);
        var o = mlx.mlx_array_new();
        return self.res(mlx.mlx_einsum(&o, subscript.ptr, v, self.s), &o);
    }
    /// Remove a value from the arena so the caller keeps ownership of it.
    fn detach(self: *Ops, x: A) void {
        for (self.items.items, 0..) |it, i| {
            if (it.ctx == x.ctx) {
                _ = self.items.orderedRemove(i);
                return;
            }
        }
    }

    // derived
    fn rmsNorm(self: *Ops, x: A, w: ?A, eps: f32) !A {
        if (w) |ww| {
            // One fused Metal kernel instead of the astype→square→mean→add→rsqrt→mul→mul→astype
            // chain; same float accumulation, one rounding of x*inv to bf16 before the weight.
            if (mlx.mlx_array_dtype(x) == .bfloat16 and mlx.mlx_array_dtype(ww) == .bfloat16) {
                var o = mlx.mlx_array_new();
                const rc = mlx.mlx_fast_rms_norm(&o, x, ww, eps, self.s);
                if (rc == 0) return self.res(rc, &o);
                _ = mlx.mlx_array_free(o);
            }
        }
        const xf = try self.astype(x, .float32);
        const sq = try self.square(xf);
        var v = try self.meanAxis(sq, -1, true);
        v = try self.addConst(v, eps);
        const inv = try self.rsqrt(v);
        var y = try self.mul(xf, inv);
        if (w) |ww| {
            const w32 = try self.astype(ww, .float32);
            y = try self.mul(y, w32);
        }
        return self.astype(y, .bfloat16);
    }
    fn siluF32(self: *Ops, x: A) !A {
        const xf = try self.astype(x, .float32);
        const sg = try self.sigmoid(xf);
        return self.mul(xf, sg);
    }
    /// `_lin`: bf16(x @ w^T); x is cast to bf16, w stored [out, in].
    fn lin(self: *Ops, x: A, w: A) !A {
        const x16 = try self.astype(x, .bfloat16);
        const wt = try self.swap(w, 0, 1);
        return self.astype(try self.matmul(x16, wt), .bfloat16);
    }
    /// `_swiglu`: bf16(silu(g) * u), g = gu[..., :d], u = gu[..., d:].
    fn swiglu(self: *Ops, gu: A, d: c_int) !A {
        const g = try self.astype(try self.sliceAxis(gu, 2, 0, d), .float32);
        const u = try self.astype(try self.sliceAxis(gu, 2, d, 2 * d), .float32);
        const sg = try self.sigmoid(g);
        const act = try self.mul(try self.mul(g, sg), u);
        return self.astype(act, .bfloat16);
    }
};

fn shapeOf(x: A) []const c_int {
    return mlx.getShape(x);
}

const NEG_INF: f32 = -std.math.inf(f32);

/// Cached `causalMask(7)` for one draft call (the 7-slot block mask every reader uses).
fn causalMask7(o: *Ops) !A {
    if (o.cm7) |m| return m;
    const m = try causalMask(o, 7);
    o.cm7 = m;
    return m;
}

/// Cached strict-lower / identity masks of the 7-slot GDN causal block.
fn gdnMasks(o: *Ops) !struct { strict: A, eyeB: A } {
    if (o.gdn_strict) |st| return .{ .strict = st, .eyeB = o.gdn_eyeB.? };
    const ar = try o.arange(0, 7, 1, .int32);
    const ai = try o.expand(ar, 1); // [7,1]
    const aj = try o.expand(ar, 0); // [1,7]
    const strict = try o.greater(ai, aj);
    const eq = try o.equal(ai, aj);
    const eye = try o.astype(eq, .float32);
    const eyeB = try o.expand(try o.expand(eye, 0), 0); // [1,1,7,7]
    o.gdn_strict = strict;
    o.gdn_eyeB = eyeB;
    return .{ .strict = strict, .eyeB = eyeB };
}

fn causalMask(o: *Ops, n: i64) !A {
    const ar = try o.arange(0, @floatFromInt(n), 1, .int32);
    const q = try o.expand(ar, 1); // [n,1]
    const k = try o.expand(ar, 0); // [1,n]
    return o.greaterEqual(q, k);
}

fn expandAt(o: *Ops, x: A, axis: c_int, times: usize) !A {
    var y = x;
    for (0..times) |_| y = try o.expand(y, axis);
    return y;
}

// ── QSA reader helpers ──

/// `_qk_prep`: RMS-norm (mean over the 256 dims) * (1+q_norm), rotary over the
/// first 64 dims (half-split: pairs `(r, r+32)`), optional per-head q scale.
fn qkPrep(o: *Ops, x: A, norm_1p: A, scale_1p: ?A, cos: A, sin: A) !A {
    const xf = try o.astype(x, .float32);
    const inv = try o.rsqrt(try o.addConst(try o.meanAxis(try o.square(xf), -1, true), EPS));
    const y = try o.mul(try o.mul(xf, inv), try o.astype(norm_1p, .float32));
    const xn = try o.astype(y, .bfloat16); // [c,7,nh,256]
    const x1 = try o.astype(try o.sliceAxis(xn, 3, 0, 32), .float32);
    const x2 = try o.astype(try o.sliceAxis(xn, 3, 32, 64), .float32);
    const cc = try o.expand(cos, 2); // [c,7,1,32]
    const ss = try o.expand(sin, 2);
    var r1 = try o.astype(try o.sub(try o.mul(x1, cc), try o.mul(x2, ss)), .bfloat16);
    var r2 = try o.astype(try o.add(try o.mul(x2, cc), try o.mul(x1, ss)), .bfloat16);
    var rest = try o.sliceAxis(xn, 3, 64, 256);
    if (scale_1p) |sc0| {
        const sc = try o.astype(sc0, .bfloat16); // [nh,256]
        r1 = try o.astype(try o.mul(r1, try o.sliceAxis(sc, 1, 0, 32)), .bfloat16);
        r2 = try o.astype(try o.mul(r2, try o.sliceAxis(sc, 1, 32, 64)), .bfloat16);
        rest = try o.astype(try o.mul(rest, try o.sliceAxis(sc, 1, 64, 256)), .bfloat16);
    }
    return o.concat(&[_]A{ r1, r2, rest }, 3);
}

const QsaOut = struct { ao: A, stats: A };

fn qsaReader(
    o: *Ops,
    lay: *const weights_mod.Layer,
    hn_conv: A,
    q_steer: ?A,
    inp: *const Inputs,
    li: usize,
    cos: A,
    sin: A,
    c: c_int,
) !QsaOut {
    const hq = if (q_steer) |qs| try o.astype(try o.add(hn_conv, qs), .bfloat16) else hn_conv;
    const hkv = if (q_steer) |qs| try o.astype(try o.add(hn_conv, try o.mulConst(qs, 0.5)), .bfloat16) else hn_conv;
    const qg = try o.reshape(try o.lin(hq, lay.wq), &[4]c_int{ c, 7, 16, 512 });
    const q_raw = try o.sliceAxis(qg, 3, 0, 256);
    const gate = try o.sliceAxis(qg, 3, 256, 512);
    const k_raw = try o.reshape(try o.lin(hkv, lay.wk), &[4]c_int{ c, 7, 2, 256 });
    const v_blk = try o.reshape(try o.lin(hkv, lay.wv), &[4]c_int{ c, 7, 2, 256 });
    const q = try qkPrep(o, q_raw, lay.q_norm_1p, lay.q_scale_1p, cos, sin);
    const k_blk = try qkPrep(o, k_raw, lay.k_norm_1p, null, cos, sin);
    const qf = try o.astype(try o.reshape(q, &[5]c_int{ c, 7, 2, 8, 256 }), .float32);

    // in-block causal attention over the 7 slots
    const kb = try o.astype(k_blk, .float32);
    const vb = try o.astype(v_blk, .float32);
    const s_blk0 = try o.mulConst(try o.einsum("cikgd,cjkd->ckgij", &[_]A{ qf, kb }), 0.0625);
    const cm = try causalMask7(o);
    const s_blk = try o.whereConst(cm, s_blk0, NEG_INF);
    const lse_blk = try o.logsumexp(s_blk, -1, true); // [c,2,8,7,1]
    const wb = try o.exp(try o.sub(s_blk, lse_blk));
    const o_blk = try o.einsum("ckgij,cjkd->ckgid", &[_]A{ wb, vb });

    // prefix attention over the target's selected QSA KV rows
    // Per-slot pre-gathered inputs are rank 4 (`[c,2048,2,256]`, c>1 groups);
    // the single-request path carries one shared table `[L,2,256]` gathered with `qsa_sel`.
    const kp4 = if (mlx.getShape(inp.qsa_k[li]).len == 4)
        inp.qsa_k[li]
    else
        try o.take0(inp.qsa_k[li], inp.qsa_sel[li]); // [c,2048,2,256]
    const kp = try o.astype(try o.transpose(kp4, &[4]c_int{ 0, 2, 1, 3 }), .float32); // [c,2,2048,256]
    const vp4 = if (mlx.getShape(inp.qsa_v[li]).len == 4)
        inp.qsa_v[li]
    else
        try o.take0(inp.qsa_v[li], inp.qsa_sel[li]);
    const vp = try o.astype(try o.transpose(vp4, &[4]c_int{ 0, 2, 1, 3 }), .float32);
    const qbs = try o.astype(try o.astype(try o.mulConst(qf, 0.0625), .bfloat16), .float32);
    const s_pre0 = try o.einsum("cikgd,cknd->ckgin", &[_]A{ qbs, kp }); // [c,2,8,7,2048]
    const ar = o.ar2048 orelse blk: {
        const a0 = try o.arange(0, 2048, 1, .int32);
        o.ar2048 = a0;
        break :blk a0;
    };
    const cnt = inp.qsa_cnt[li]; // [c] i32
    const ar_r = try o.expand(ar, 0); // [1,2048]
    const cnt_c = try o.expand(cnt, 1); // [c,1]
    var m = try o.less(ar_r, cnt_c); // [c,2048]
    m = try expandAt(o, m, 1, 3); // [c,1,1,1,2048]
    const s_pre = try o.whereConst(m, s_pre0, NEG_INF);
    // logsumexp over an all-masked row is NaN, so select a safe value by has_pre
    const lse_pre_raw = try o.logsumexp(s_pre, -1, true); // [c,2,8,7,1]
    var has_pre = try o.greaterInt(cnt, 0); // [c]
    has_pre = try expandAt(o, has_pre, 1, 4); // [c,1,1,1,1]
    const lse_pre = try o.whereConst(has_pre, lse_pre_raw, NEG_INF); // -inf when no keys
    const lse_pre_sub = try o.whereConst(has_pre, lse_pre_raw, 0.0);
    const p_pre = try o.astype(
        try o.astype(try o.exp(try o.sub(s_pre, lse_pre_sub)), .bfloat16),
        .float32,
    );
    const o_pre = try o.einsum("ckgin,cknd->ckgid", &[_]A{ p_pre, vp });

    // sink + merge
    const lse_kv = try o.logaddexp(lse_pre, lse_blk);
    var sink = try o.reshape(lay.sink, &[2]c_int{ 2, 8 });
    sink = try o.expand(sink, 0); // [1,2,8]
    sink = try o.expand(sink, 3); // [1,2,8,1]
    sink = try o.expand(sink, 4); // [1,2,8,1,1]
    const lse_all = try o.logaddexp(lse_kv, sink);
    const w_blk = try o.exp(try o.sub(lse_blk, lse_all));
    const w_pre = try o.exp(try o.sub(lse_pre, lse_all));
    const oc = try o.add(try o.mul(w_blk, o_blk), try o.mul(w_pre, o_pre)); // [c,2,8,7,256]
    const o4 = try o.reshape(try o.transpose(oc, &[5]c_int{ 0, 3, 1, 2, 4 }), &[4]c_int{ c, 7, 16, 256 });
    const gate_f = try o.astype(gate, .float32);
    const ao_h = try o.astype(try o.mul(o4, try o.sigmoid(gate_f)), .bfloat16);
    const ao = try o.lin(try o.reshape(ao_h, &[3]c_int{ c, 7, 4096 }), lay.wo);

    const ps = try o.sigmoid(try o.sub(sink, lse_kv)); // [c,2,8,7,1]
    const ps_t = try o.reshape(try o.transpose(ps, &[5]c_int{ 0, 3, 1, 2, 4 }), &[3]c_int{ c, 7, 16 });
    const tl = try o.tanh(try o.mulConst(lse_kv, 0.1));
    const tl_t = try o.reshape(try o.transpose(tl, &[5]c_int{ 0, 3, 1, 2, 4 }), &[3]c_int{ c, 7, 16 });
    const stats = try o.concat(&[_]A{ ps_t, tl_t }, 2);
    return .{ .ao = ao, .stats = stats };
}

// ── conv2 (attn/mlp sublayer conv) ──

/// `_conv2`: two-tap conv over the 7 slots; `base` is one [2,H] tap pair.
fn conv2(o: *Ops, x: A, a0: A, a1: A, base: A, c: c_int) !A {
    const xb = try o.astype(try o.reshape(x, &[4]c_int{ c, 7, 128, 16 }), .float32);
    const xprev = try o.sliceAxis(xb, 1, 0, 6);
    const z = try o.zeros(&[4]c_int{ c, 1, 128, 16 }, .float32);
    const prev = try o.concat(&[_]A{ z, xprev }, 1);
    const b0 = try o.reshape(try o.astype(try o.sliceAxis(base, 0, 0, 1), .float32), &[4]c_int{ 1, 1, 128, 16 });
    const b1 = try o.reshape(try o.astype(try o.sliceAxis(base, 0, 1, 2), .float32), &[4]c_int{ 1, 1, 128, 16 });
    const a0e = try o.expand(a0, 3);
    const a1e = try o.expand(a1, 3);
    const t0 = try o.mul(try o.add(b0, a0e), xb);
    const t1 = try o.mul(try o.add(b1, a1e), prev);
    return o.reshape(try o.astype(try o.add(t0, t1), .bfloat16), &[3]c_int{ c, 7, H });
}

fn convPrep(o: *Ops, hn: A, ak: A, base: A, c: c_int) !A {
    const bpre = try o.reshape(try o.sliceAxis(base, 0, 0, 1), &[2]c_int{ 2, H });
    return conv2(o, hn, try o.sliceAxis(ak, 2, 0, 128), try o.sliceAxis(ak, 2, 128, 256), bpre, c);
}

fn convFinish(o: *Ops, sub: A, ak: A, base: A, res: A, c: c_int) !A {
    const bfin = try o.reshape(try o.sliceAxis(base, 0, 1, 2), &[2]c_int{ 2, H });
    const cf = try conv2(o, sub, try o.sliceAxis(ak, 2, 256, 384), try o.sliceAxis(ak, 2, 384, 512), bfin, c);
    return o.astype(try o.add(res, cf), .bfloat16);
}

// ── GDN (CLSM) reader ──

/// `_l2n`: x * rsqrt(sum(x^2, -1) + 1e-6) (sum, no weight).
fn l2n(o: *Ops, x: A) !A {
    const s = try o.addConst(try o.sumAxis(try o.square(x), -1, true), 1e-6);
    return o.mul(x, try o.rsqrt(s));
}

/// `_gdn_conv`: 4-tap causal conv with 3 boundary rows prepended to the block.
fn gdnConv(o: *Ops, cur: A, bnd: A, bnd_valid: A, w: A) !A {
    const cs = shapeOf(cur);
    const C = cs[2];
    const bv = try o.expand(bnd_valid, 2); // [c,3,1]
    const bf = try o.astype(bnd, .float32);
    const bm = try o.where(bv, bf, try o.mulConst(bf, 0.0));
    const cf = try o.astype(cur, .float32);
    const seq = try o.concat(&[_]A{ bm, cf }, 1); // [c,10,C]
    var acc: ?A = null;
    // accumulate newest tap first: `w[:,3]*s3 + w[:,2]*s2 + w[:,1]*s1 + w[:,0]*s0`
    for (0..4) |i| {
        const t: usize = 3 - i;
        const wt = try o.reshape(
            try o.astype(try o.sliceAxis(w, 1, @intCast(t), @intCast(t + 1)), .float32),
            &[3]c_int{ 1, 1, C },
        );
        const seg = try o.sliceAxis(seq, 1, @intCast(t), @intCast(t + 7));
        const term = try o.mul(wt, seg);
        acc = if (acc) |a0| try o.add(a0, term) else term;
    }
    return acc.?;
}

/// Readonly GDN contraction in the reference's shape (`bhk,hvk->bhv`, one
/// request at a time). The 4-D batched form (`cqhk,chvk->cqhv`) lowers to a
/// different contraction order in MLX and drifts ~1 ULP from the reference,
/// which the GDN norm's rsqrt then amplifies.
fn gdnReadonlyEinsum(o: *Ops, q_f: A, Sb: A, c: c_int) !A {
    const nc: usize = @intCast(c);
    if (nc == 1) {
        const q3 = try o.reshape(q_f, &[3]c_int{ 7, 32, 128 });
        const s3 = try o.reshape(Sb, &[3]c_int{ 32, 128, 128 });
        const out = try o.einsum("bhk,hvk->bhv", &[_]A{ q3, s3 });
        return o.reshape(out, &[4]c_int{ 1, 7, 32, 128 });
    }
    if (nc > 16) return error.Unsupported;
    var rows: [16]A = undefined;
    for (0..nc) |r| {
        const q1 = try o.sliceAxis(q_f, 0, @intCast(r), @intCast(r + 1)); // [1,7,32,128]
        const s1 = try o.sliceAxis(Sb, 0, @intCast(r), @intCast(r + 1)); // [1,32,128,128]
        const q3 = try o.reshape(q1, &[3]c_int{ 7, 32, 128 });
        const s3 = try o.reshape(s1, &[3]c_int{ 32, 128, 128 });
        rows[r] = try o.einsum("bhk,hvk->bhv", &[_]A{ q3, s3 }); // [7,32,128]
    }
    return o.stack(rows[0..nc], 0); // [c,7,32,128]
}

/// repeat each of the 16 key heads twice -> 32 value heads (`hv = hk*2 + r`).
fn repeatHeads(o: *Ops, x: A, c: c_int) !A {
    const y = try o.reshape(x, &[5]c_int{ c, 7, 16, 1, 128 });
    const y2 = try o.concat(&[_]A{ y, y }, 3);
    return o.reshape(y2, &[4]c_int{ c, 7, 32, 128 });
}

fn gdnReader(
    o: *Ops,
    gp: *const weights_mod.GdnWeights,
    hn_conv: A,
    q_steer: ?A,
    inp: *const Inputs,
    pool_idx: usize,
    valid_b: A,
    c: c_int,
) !A {
    const hq = if (q_steer) |qs| try o.astype(try o.add(hn_conv, qs), .bfloat16) else hn_conv;
    const q_d = try o.lin(hq, gp.wq); // [c,7,2048]
    const z = try o.lin(hn_conv, gp.wz); // [c,7,4096]
    const bx = inp.gdn_bnd_x[pool_idx]; // [c,3,H]

    // gather the per-request target state and zero it for invalid rows
    const slot = inp.gdn_slot; // [c] i32
    const ge0 = try o.greaterEqualInt(slot, 0);
    const s_valid = try o.logicalAnd(ge0, valid_b);
    const safe_slot = try o.maxInt(slot, 0);
    const S_raw = try o.take0(inp.gdn_ssm[pool_idx], safe_slot); // [c,32,128,128]
    const Sf_raw = try o.astype(S_raw, .float32);
    var sv4 = try o.expand(s_valid, 1);
    sv4 = try o.expand(sv4, 1);
    sv4 = try o.expand(sv4, 1); // [c,1,1,1]
    const Sf = try o.where(sv4, Sf_raw, try o.mulConst(Sf_raw, 0.0));

    var out: A = undefined;
    if (gp.mode == .readonly) {
        const q_bnd = try o.lin(bx, gp.wq); // [c,3,2048]
        const qc = try gdnConv(o, q_d, q_bnd, inp.gdn_bnd_valid, gp.conv_q); // f32 [c,7,2048]
        const qs = try o.siluF32(try o.reshape(qc, &[4]c_int{ c, 7, 16, 128 }));
        const ql = try l2n(o, qs);
        const q = try repeatHeads(o, ql, c);
        const q_f = try o.astype(try o.astype(q, .bfloat16), .float32);
        const Sb = try o.astype(try o.astype(Sf, .bfloat16), .float32);
        out = try o.mulConst(try gdnReadonlyEinsum(o, q_f, Sb, c), 0.08838834764831845);
    } else {
        const kv = try o.lin(hn_conv, gp.wkv); // [c,7,6144]
        const a = try o.astype(try o.lin(hn_conv, gp.wa), .float32); // [c,7,32]
        const b = try o.astype(try o.lin(hn_conv, gp.wb), .float32);
        const bnd_q = try o.lin(bx, gp.wq);
        const bnd_kv = try o.lin(bx, gp.wkv);
        const bnd_qkv = try o.concat(&[_]A{ bnd_q, bnd_kv }, 2); // [c,3,8192]
        const conv_w = try o.concat(&[_]A{ gp.conv_q, gp.conv_kv }, 0); // [8192,4] f32
        const cur = try o.concat(&[_]A{ q_d, kv }, 2); // [c,7,8192]
        const cc = try gdnConv(o, cur, bnd_qkv, inp.gdn_bnd_valid, conv_w); // f32 [c,7,8192]
        const qc = try o.sliceAxis(cc, 2, 0, 2048);
        const kc = try o.sliceAxis(cc, 2, 2048, 4096);
        const vc = try o.sliceAxis(cc, 2, 4096, 8192);
        const qs = try o.siluF32(try o.reshape(qc, &[4]c_int{ c, 7, 16, 128 }));
        const ks = try o.siluF32(try o.reshape(kc, &[4]c_int{ c, 7, 16, 128 }));
        const q = try repeatHeads(o, try l2n(o, qs), c); // [c,7,32,128] f32
        const k = try repeatHeads(o, try l2n(o, ks), c);
        const v = try o.siluF32(try o.reshape(vc, &[4]c_int{ c, 7, 32, 128 }));

        const xsp = try o.add(a, try o.astype(gp.dt_bias, .float32));
        const x20 = try o.minWithConst(xsp, 20.0);
        const sp = try o.where(try o.greaterConst(xsp, 20.0), xsp, try o.log1p(try o.exp(x20)));
        const aexp = try o.exp(try o.astype(gp.a_log, .float32));
        const gg = try o.neg(try o.mul(sp, aexp));
        const beta = try o.sigmoid(b);

        const qh = try o.transpose(q, &[4]c_int{ 0, 2, 1, 3 }); // [c,32,7,128]
        const kh = try o.transpose(k, &[4]c_int{ 0, 2, 1, 3 });
        const vh = try o.transpose(v, &[4]c_int{ 0, 2, 1, 3 });
        const gh = try o.transpose(gg, &[3]c_int{ 0, 2, 1 }); // [c,32,7]
        const bh = try o.transpose(beta, &[3]c_int{ 0, 2, 1 });
        const cg = try o.cumulativeSum(gh, -1);
        const gm = try gdnMasks(o);
        const cgi = try o.expand(cg, 3); // [c,32,7,1]
        const cgj = try o.expand(cg, 2); // [c,32,1,7]
        const ediff = try o.exp(try o.sub(cgi, cgj));
        const pd = try o.where(gm.strict, ediff, try o.mulConst(ediff, 0.0));
        const eyeB = gm.eyeB; // [1,1,7,7]
        const kkT = try o.matmul(kh, try o.swap(kh, 2, 3));
        const qkT = try o.matmul(try o.mulConst(qh, 0.08838834764831845), try o.swap(kh, 2, 3));
        const bhi = try o.expand(bh, 3); // [c,32,7,1]
        const L = try o.mul(try o.mul(kkT, bhi), pd);
        const L2 = try o.matmul(L, L);
        const L4 = try o.matmul(L2, L2);
        const inv = try o.matmul(
            try o.matmul(try o.sub(eyeB, L), try o.add(eyeB, L2)),
            try o.add(eyeB, L4),
        );
        const qh_f = try o.astype(try o.astype(qh, .bfloat16), .float32);
        const kh_f = try o.astype(try o.astype(kh, .bfloat16), .float32);
        const Skv = try o.transpose(
            try o.astype(try o.astype(Sf, .bfloat16), .float32),
            &[4]c_int{ 0, 1, 3, 2 },
        );
        const r_q = try o.matmul(qh_f, Skv);
        const r_k = try o.matmul(kh_f, Skv);
        const ecg = try o.expand(try o.exp(cg), 3);
        const rhs = try o.mul(try o.sub(vh, try o.mul(r_k, ecg)), bhi);
        const delta = try o.matmul(inv, rhs);
        const qk_mat = try o.mul(qkT, try o.add(pd, eyeB));
        const intra = try o.matmul(qk_mat, delta);
        const ot = try o.add(
            try o.mul(try o.mulConst(r_q, 0.08838834764831845), ecg),
            intra,
        );
        out = try o.transpose(ot, &[4]c_int{ 0, 2, 1, 3 }); // [c,7,32,128]
    }

    const inv_o = try o.rsqrt(try o.addConst(try o.meanAxis(try o.square(out), -1, true), EPS));
    const zf = try o.astype(try o.reshape(z, &[4]c_int{ c, 7, 32, 128 }), .float32);
    const zg = try o.sigmoid(zf);
    const nw = try o.astype(gp.norm_w, .float32);
    const og = try o.mul(try o.mul(try o.mul(out, inv_o), nw), zg);
    const og16 = try o.astype(try o.reshape(og, &[3]c_int{ c, 7, 4096 }), .bfloat16);
    const ret = try o.lin(og16, gp.out_proj);
    return ret;
}

fn clsmGate(
    o: *Ops,
    gp: *const weights_mod.GdnWeights,
    ao: A,
    go: A,
    stats: A,
    hn_conv: A,
    c: c_int,
) !A {
    const c7 = c * 7;
    const s_lat = try o.add(
        try o.matmul(try o.reshape(stats, &[2]c_int{ c7, 32 }), try o.swap(gp.s_down_w, 0, 1)),
        gp.s_down_b,
    ); // f32 [c7,128]
    const h_dn = try o.lin(try o.reshape(hn_conv, &[2]c_int{ c7, H }), gp.h_down);
    const pre = try o.add(try o.astype(h_dn, .float32), s_lat);
    const lat = try o.astype(try o.siluF32(pre), .bfloat16);
    const dyn = try o.lin(lat, gp.gate_up); // bf16 [c7,H]
    const th = try o.tanh(try o.astype(dyn, .float32));
    const fact = try o.add(try o.astype(gp.base_scale, .float32), try o.mulConst(th, 0.5));
    const go2 = try o.reshape(go, &[2]c_int{ c7, H });
    const ao2 = try o.reshape(ao, &[2]c_int{ c7, H });
    const gated = try o.astype(try o.mul(try o.astype(go2, .float32), fact), .bfloat16);
    const out = try o.astype(try o.add(ao2, gated), .bfloat16);
    return o.reshape(out, &[3]c_int{ c, 7, H });
}

// ── QSP bridge hop ──

const BridgeOut = struct { e_in: A, u: A, u_mod: A, steer_in: A };

fn bridgeHop(
    o: *Ops,
    p: *const Pack,
    hv: *const weights_mod.Hop,
    h: A,
    raw_e: A,
    emb: A,
    lm_head: A,
    u_prev: ?A,
    c: c_int,
) !BridgeOut {
    const c6 = c * 6;

    // read branch: slots 0..5 predict the next-slot embedding
    const hq = try o.rmsNorm(try o.sliceAxis(h, 1, 0, 6), hv.read_norm, EPS); // [c,6,H]
    const gd = try o.lin(hq, hv.w_read_gd); // [c,6,768]
    const va = try o.swiglu(gd, 384); // [c,6,384]
    const h_q = try o.astype(try o.add(hq, try o.lin(va, hv.read_up)), .bfloat16); // [c,6,H]
    // Cached shortlist rows of the target tables (`bind` pre-gathers these
    // once); the plain gather stays for callers without a bound target.
    const lm_core = p.lm_core orelse try o.take0(lm_head, p.core_ids); // [8192,H]
    const logits_core = try o.astype(try o.matmul(h_q, try o.swap(lm_core, 0, 1)), .float32);
    const c_logits = try o.astype(try o.lin(h_q, hv.router), .float32); // [c,6,1024]
    const part = try o.argpartition(try o.neg(c_logits), 1, 2); // top-2 (unsorted)
    const top_c = try o.sliceAxis(part, 2, 0, 2); // [c,6,2]
    const top_flat = try o.reshape(top_c, &[1]c_int{ c6 * 2 });
    const dyn_ids = try o.reshape(try o.take0(p.cluster_token_ids, top_flat), &[2]c_int{ c6, 512 });
    const dyn_nov = try o.reshape(try o.take0(p.cluster_is_novel, top_flat), &[2]c_int{ c6, 512 });
    const flat_ids = try o.reshape(dyn_ids, &[1]c_int{ c6 * 512 });

    // `lm_head.dot` fallback for plain bf16 tables: f32 gather-dot (ids [S,K], x [S,H])
    const dyn_rows = try o.astype(
        try o.reshape(try o.take0(lm_head, flat_ids), &[3]c_int{ c6, 512, H }),
        .float32,
    );
    const hq_flat = try o.expand(try o.reshape(try o.astype(h_q, .float32), &[2]c_int{ c6, H }), 1);
    const ldot = try o.reshape(
        try o.matmul(hq_flat, try o.swap(dyn_rows, 1, 2)),
        &[2]c_int{ c6, 512 },
    );
    const logits_dyn = try o.whereConst(dyn_nov, ldot, -1.0e9);

    const lcore2 = try o.reshape(logits_core, &[2]c_int{ c6, 8192 });
    const allv = try o.concat(&[_]A{ lcore2, logits_dyn }, 1); // [c6,8704]
    const pv = try o.softmax(try o.mulConst(allv, hv.beta), -1);
    const p_core = try o.astype(try o.sliceAxis(pv, 1, 0, 8192), .bfloat16);
    const p_dyn = try o.astype(try o.sliceAxis(pv, 1, 8192, 8704), .bfloat16);

    const emb_core = p.emb_core orelse try o.take0(emb, p.core_ids);
    const e_core = try o.astype(try o.matmul(p_core, emb_core), .float32);
    const dyn_emb = try o.astype(
        try o.reshape(try o.take0(emb, flat_ids), &[3]c_int{ c6, 512, H }),
        .float32,
    );
    const mix = try o.einsum("sk,skh->sh", &[_]A{ try o.astype(p_dyn, .float32), dyn_emb });
    const e_pred = try o.astype(try o.add(e_core, mix), .bfloat16);
    const e_in = try o.concat(
        &[_]A{ try o.expand(raw_e, 1), try o.reshape(e_pred, &[3]c_int{ c, 6, H }) },
        1,
    ); // [c,7,H]

    // spine: 8-head causal attention over the 7 slots + message/recurrence
    const en_all = try o.astype(try o.lin(try o.rmsNorm(e_in, hv.emb_norm, EPS), hv.w_en_all), .float32);
    const hn_all = try o.astype(try o.lin(try o.rmsNorm(h, hv.state_norm, EPS), hv.w_hn_all), .float32);
    const q_p = try o.sliceAxis(hn_all, 2, 0, 512);
    const gq_p = try o.sliceAxis(hn_all, 2, 512, 1024);
    const cx = try o.sliceAxis(hn_all, 2, 1024, 1536);
    const k_p = try o.sliceAxis(en_all, 2, 0, 512);
    const v_p = try o.sliceAxis(en_all, 2, 512, 1024);
    const adj = try o.sliceAxis(en_all, 2, 1024, 1536);
    const ge = try o.sliceAxis(en_all, 2, 1536, 2048);
    const e_lat = try o.sliceAxis(en_all, 2, 2048, 2560);
    const qh = try o.transpose(try o.reshape(q_p, &[4]c_int{ c, 7, 8, 64 }), &[4]c_int{ 0, 2, 1, 3 });
    const kh = try o.transpose(try o.reshape(k_p, &[4]c_int{ c, 7, 8, 64 }), &[4]c_int{ 0, 2, 1, 3 });
    const vh = try o.transpose(try o.reshape(v_p, &[4]c_int{ c, 7, 8, 64 }), &[4]c_int{ 0, 2, 1, 3 });
    const sc0 = try o.mulConst(try o.matmul(qh, try o.swap(kh, 2, 3)), 0.125);
    const sc1 = try o.add(sc0, try o.expand(p.qsp_alibi, 0)); // [1,8,7,7]
    const cm = try causalMask7(o);
    const sc = try o.whereConst(cm, sc1, NEG_INF);
    const agg = try o.matmul(try o.softmax(sc, -1), vh); // [c,8,7,64]
    const agg3 = try o.reshape(
        try o.transpose(agg, &[4]c_int{ 0, 2, 1, 3 }),
        &[3]c_int{ c, 7, 512 },
    );
    const gate = try o.sigmoid(try o.add(
        try o.add(gq_p, ge),
        try o.astype(hv.gate_bias, .float32),
    ));
    const msg = try o.mul(gate, try o.add(agg3, adj));
    var u = msg;
    if (u_prev) |up| {
        const rb = try o.sigmoid(try o.astype(hv.rec_bias, .float32));
        u = try o.add(try o.mul(rb, up), msg);
    }
    const u_mod = try o.astype(
        try o.mul(u, try o.addConst(try o.tanh(cx), 1.0)),
        .bfloat16,
    );
    const steer_in = try o.concat(
        &[_]A{ try o.astype(e_lat, .bfloat16), try o.astype(u, .bfloat16) },
        2,
    ); // [c,7,1024]
    return .{ .e_in = e_in, .u = u, .u_mod = u_mod, .steer_in = steer_in };
}

// ── full draft forward ──

pub const TraceEntry = struct { name: []u8, x: A };

pub fn draft(a: std.mem.Allocator, s: S, p: *const Pack, inp: Inputs) !Outputs {
    return draftTrace(a, s, p, inp, null);
}

/// Retain an extra handle (shares storage via `mlx_array_set`) so a trace entry
/// outlives the `Ops` arena that owns the forward's intermediates.
fn retain(x: A) !A {
    var h = mlx.mlx_array_new();
    if (mlx.mlx_array_set(&h, x) != 0) return error.MlxError;
    return h;
}

fn tpush(alloc: std.mem.Allocator, tr: ?*std.ArrayList(TraceEntry), name: []const u8, x: A) !void {
    if (tr) |t| try t.append(alloc, .{ .name = try alloc.dupe(u8, name), .x = try retain(x) });
}

fn tpushL(alloc: std.mem.Allocator, tr: ?*std.ArrayList(TraceEntry), base: []const u8, li: usize, x: A) !void {
    if (tr) |t| {
        const name = try std.fmt.allocPrint(alloc, "{s}{d}", .{ base, li });
        try t.append(alloc, .{ .name = name, .x = try retain(x) });
    }
}

pub fn draftTrace(a: std.mem.Allocator, s: S, p: *const Pack, inp: Inputs, tr: ?*std.ArrayList(TraceEntry)) !Outputs {
    var o = Ops.init(a, s);
    errdefer o.deinit();
    const c = inp.c;
    const valid_b = inp.valid_prev; // [c] bool
    const v_b2 = try o.expand(valid_b, 1); // [c,1]
    const v_b3 = try o.expand(v_b2, 2); // [c,1,1]

    // ── entry: anchor embedding + aux fusion ──
    const raw_e = try o.take0(inp.emb, inp.anc_tok); // [c,H]
    const aux = inp.aux_prev; // [c,5,H]
    var aux_parts: [5]A = undefined;
    for (0..5) |i| {
        const a_i = try o.sliceAxis(aux, 1, @intCast(i), @intCast(i + 1)); // [c,1,H]
        const an = try o.rmsNorm(a_i, p.aux_norm_w[i], EPS);
        aux_parts[i] = try o.whereZero(v_b3, an);
    }
    const aux_cat = try o.reshape(try o.concat(&aux_parts, 1), &[2]c_int{ c, 5 * H });
    const aux_lat = try o.astype(try o.siluF32(try o.lin(aux_cat, p.aux_down)), .bfloat16);
    const h_fused = try o.astype(try o.add(inp.h_prev, try o.lin(aux_lat, p.aux_up)), .bfloat16);

    // dual norms + mtp/slot-init deltas
    const ef = try o.astype(raw_e, .float32);
    const e_sq = try o.meanAxis(try o.square(ef), -1, true); // [c,1]
    const anc_rms = try o.sqrt(try o.maxWithConst(e_sq, 1e-6));
    const e_inv = try o.rsqrt(try o.addConst(e_sq, EPS));
    const e_n_mtp = try o.astype(
        try o.mul(try o.mul(ef, e_inv), try o.astype(p.mtp_ew, .float32)),
        .bfloat16,
    );
    const e_n_si = try o.astype(
        try o.mul(try o.mul(ef, e_inv), try o.astype(p.si_ew, .float32)),
        .bfloat16,
    );
    const h_n_mtp = try o.whereZero(v_b2, try o.rmsNorm(h_fused, p.mtp_hw, EPS));
    const h_n_si = try o.whereZero(v_b2, try o.rmsNorm(h_fused, p.si_hw, EPS));
    const mtp_delta = try o.lin(try o.concat(&[_]A{ e_n_mtp, h_n_mtp }, 1), p.mtp_eh); // [c,H]
    const si_cat = try o.concat(&[_]A{ e_n_si, h_n_si }, 1); // [c,2H]
    const si_lat_raw = try o.lin(si_cat, p.si_down); // [c,3072]
    const si_lat = try o.reshape(
        try o.astype(try o.siluF32(si_lat_raw), .bfloat16),
        &[3]c_int{ c, 6, 512 },
    );
    var td_parts: [6]A = undefined;
    for (0..6) |j| {
        const sj = try o.sliceAxis(si_lat, 1, @intCast(j), @intCast(j + 1)); // [c,1,512]
        const uj = try o.sliceAxis(p.si_up, 0, @intCast(j), @intCast(j + 1)); // [1,512,H]
        td_parts[j] = try o.matmul(try o.astype(sj, .float32), try o.astype(uj, .float32));
    }
    const tail_delta = try o.astype(try o.concat(&td_parts, 1), .bfloat16); // [c,6,H]
    const td_masked = try o.whereZero(v_b3, tail_delta);
    const si_embed = try o.expand(try o.astype(p.si_embed, .float32), 0); // [1,6,H]
    const hs = try o.astype(
        try o.mul(
            try o.expand(anc_rms, 1), // [c,1,1]
            try o.add(si_embed, try o.astype(td_masked, .float32)),
        ),
        .bfloat16,
    );
    const h0 = try o.where(v_b2, try o.astype(try o.add(raw_e, mtp_delta), .bfloat16), raw_e);
    var h = try o.concat(&[_]A{ try o.expand(h0, 1), hs }, 1); // [c,7,H]

    // 5-layer context conditioning (taps = aux[0..4], h_prev)
    var tp: [6]A = undefined;
    for (0..5) |i| {
        const a_i = try o.sliceAxis(aux, 1, @intCast(i), @intCast(i + 1));
        tp[i] = try o.whereZero(v_b3, a_i);
    }
    const hp3 = try o.expand(inp.h_prev, 1);
    tp[5] = try o.whereZero(v_b3, hp3);
    const taps6 = try o.concat(&tp, 1); // [c,6,H]
    const base_ctx = try o.lin(try o.reshape(taps6, &[2]c_int{ c, 6 * H }), p.ctx_proj); // [c,H]
    const probs = try o.expand(try o.astype(p.probs_5x6, .float32), 0); // [1,5,6]
    const res_ctx = try o.astype(
        try o.matmul(probs, try o.astype(taps6, .float32)),
        .bfloat16,
    ); // [c,5,H]
    const raw_ctx = try o.astype(try o.add(try o.expand(base_ctx, 1), res_ctx), .bfloat16);
    const ctx5 = try o.rmsNorm(raw_ctx, p.ctx_norm_w, EPS);
    var cd: [5]A = undefined;
    for (0..5) |l| {
        cd[l] = try o.lin(try o.sliceAxis(ctx5, 1, @intCast(l), @intCast(l + 1)), p.w_ctx_inject[l]); // [c,1,H]
    }
    h = try o.where(v_b3, try o.astype(try o.add(h, cd[0]), .bfloat16), h);
    var hn = try o.rmsNorm(h, p.layers[0].in_norm, EPS);
    try tpush(a, tr, "raw_e", raw_e);
    try tpush(a, tr, "h_fused", h_fused);
    try tpush(a, tr, "mtp_cat", try o.concat(&[_]A{ e_n_mtp, h_n_mtp }, 1));
    try tpush(a, tr, "si_cat", si_cat);
    try tpush(a, tr, "mtp_delta", mtp_delta);
    try tpush(a, tr, "tail_delta", tail_delta);
    try tpush(a, tr, "ctxd0", cd[0]);
    try tpush(a, tr, "h0", h); // the whole 7-row block incl. ctx_delta[0]
    try tpush(a, tr, "hn0", hn);

    // RoPE cos/sin for positions a..a+6
    const pos_c = try o.astype(inp.anc_pos, .float32); // [c]
    const ar7 = try o.arange(0, 7, 1, .float32); // [7]
    const pos = try o.add(try o.expand(pos_c, 1), try o.expand(ar7, 0)); // [c,7]
    const inv = try expandAt(&o, try o.astype(p.rope_inv_freq, .float32), 0, 2); // [1,1,32]
    const ang = try o.mul(try o.expand(pos, 2), inv); // [c,7,32]
    const cos = try o.cos(ang);
    const sin = try o.sin(ang);

    // ── 5-layer backbone ──
    var q_steer: ?A = null;
    var u_spine: ?A = null; // [c,7,512] f32 (final values from hop 3)
    var e_in_last: ?A = null; // [c,7,H] bf16
    for (0..5) |li| {
        const lay = &p.layers[li];
        try tpushL(a, tr, "h_in", li, h);
        try tpushL(a, tr, "hn_in", li, hn);
        if (q_steer) |qsv| try tpushL(a, tr, "qs", li, qsv);
        const res_attn = h;
        const ak = try o.lin(hn, lay.attn_proj); // [c,7,512]
        const hn_conv = try convPrep(&o, hn, ak, lay.attn_base, c);
        try tpushL(a, tr, "hnc_a", li, hn_conv);
        try tpushL(a, tr, "ak", li, ak);
        const qr = try qsaReader(&o, lay, hn_conv, q_steer, &inp, li, cos, sin, c);
        var ao = qr.ao;
        const stats = qr.stats;
        try tpushL(a, tr, "stats", li, stats);
        try tpushL(a, tr, "ao_raw", li, ao);
        // QSA output adapter
        const ad = try o.astype(try o.siluF32(try o.lin(ao, lay.oad_down)), .bfloat16);
        ao = try o.astype(try o.add(ao, try o.lin(ad, lay.oad_up)), .bfloat16);
        if (lay.gdn) |*gp| {
            const pool_idx: usize = if (gp.target_lid == 34) 0 else 1;
            const go = try gdnReader(&o, gp, hn_conv, q_steer, &inp, pool_idx, valid_b, c);
            ao = try clsmGate(&o, gp, ao, go, stats, hn_conv, c);
        }
        try tpushL(a, tr, "ao_fin", li, ao);
        h = try convFinish(&o, ao, ak, lay.attn_base, res_attn, c);
        try tpushL(a, tr, "h_mid", li, h);
        hn = try o.rmsNorm(h, lay.post_norm, EPS);
        try tpushL(a, tr, "hn_mid", li, hn);

        // MLP sublayer
        const res_mlp = h;
        const mk = try o.lin(hn, lay.mlp_proj);
        const hn_conv_m = try convPrep(&o, hn, mk, lay.mlp_base, c);
        const gu = try o.lin(hn_conv_m, lay.w_gu); // [c,7,12288]
        const act = try o.swiglu(gu, I_MLP);
        const mo = try o.lin(act, lay.w_down);
        try tpushL(a, tr, "mo", li, mo);
        h = try convFinish(&o, mo, mk, lay.mlp_base, res_mlp, c);
        try tpushL(a, tr, "h_mlp", li, h);

        if (li == 4) {
            hn = try o.rmsNorm(h, p.final_norm, EPS);
        } else {
            if (!p.cfg.enable_qsp_bridge) return error.Unsupported;
            const hv = &p.hops[li];
            const br = try bridgeHop(&o, p, hv, h, raw_e, inp.emb, inp.lm_head, u_spine, c);
            u_spine = br.u;
            e_in_last = br.e_in;
            const wproj = try o.astype(try o.lin(br.u_mod, hv.write_proj), .float32);
            const hf = try o.astype(h, .float32);
            const hsq = try o.meanAxis(try o.square(hf), -1, true);
            const rmsv = try o.sqrt(try o.maxWithConst(hsq, 1e-30));
            const dh = try o.mul(try o.mulConst(rmsv, hv.write_scale), wproj);
            h = try o.astype(try o.add(hf, dh), .bfloat16);
            h = try o.where(v_b3, try o.astype(try o.add(h, cd[li + 1]), .bfloat16), h);
            hn = try o.rmsNorm(h, p.layers[li + 1].in_norm, EPS);
            q_steer = try o.lin(br.steer_in, hv.steer_out); // [c,7,H]
        }
    }
    const h_raw = hn; // final-normed hidden [c,7,H]
    try tpush(a, tr, "h_raw", h_raw);
    try tpush(a, tr, "h_end", h);
    const n_ops_backbone = o.n_ops;

    // ── pass-1 shortlist from the target LM head ──
    const p1 = try o.astype(
        try o.matmul(try o.astype(h_raw, .bfloat16), try o.swap(inp.lm_head, 0, 1)),
        .float32,
    ); // [c,7,V]
    const part = try o.argpartition(try o.neg(p1), K_CAND - 1, 2);
    const cand = try o.sliceAxis(part, 2, 0, K_CAND); // [c,7,1024] i32

    // Every step's 1024 candidate rows are known from pass-1: gather and
    // cast them once up front instead of seven gathers inside the tail loop.
    const cand_rows4 = try o.reshape(
        try o.astype(
            try o.take0(inp.lm_head, try o.reshape(cand, &[2]c_int{ c * 7, K_CAND })),
            .float32,
        ),
        &[4]c_int{ c, 7, K_CAND, H },
    );

    // ── 7-step causal tail corrector (greedy) ──
    var cur = inp.anc_tok; // [c] i32
    var toks: [7]A = undefined;
    var ks: [7]A = undefined;
    var vs_arr: [7]A = undefined;
    for (0..7) |si| {
        const s_i: c_int = @intCast(si);
        const e_cur = try o.take0(inp.emb, cur); // [c,H]
        const w_cur = try o.take0(inp.lm_head, cur);
        // innovation prep
        const eh = try o.sliceAxis(e_in_last.?, 1, s_i, s_i + 1); // [c,1,H]
        const diff = try o.astype(
            try o.sub(try o.expand(try o.astype(e_cur, .float32), 1), try o.astype(eh, .float32)),
            .bfloat16,
        );
        const din = try o.rmsNorm(diff, p.innov_norm, EPS); // [c,1,H]
        const u_s = try o.sliceAxis(u_spine.?, 1, s_i, s_i + 1); // [c,1,512] f32
        const u_n = try o.rmsNorm(try o.astype(u_s, .bfloat16), p.spine_norm, EPS);
        const innov_in = try o.reshape(
            try o.concat(&[_]A{ din, u_n }, 2),
            &[2]c_int{ c, 2560 },
        );
        const in_lat = try o.astype(try o.siluF32(try o.lin(innov_in, p.innov_down)), .bfloat16);
        const hs_s = try o.sliceAxis(h_raw, 1, s_i, s_i + 1); // [c,1,H]
        const m = try o.astype(
            try o.add(try o.reshape(hs_s, &[2]c_int{ c, H }), try o.lin(in_lat, p.innov_up)),
            .bfloat16,
        ); // [c,H]
        // SwiGLU residual
        const hn_t = try o.rmsNorm(try o.expand(m, 1), p.tail_hn, EPS); // [c,1,H]
        const en_t = try o.rmsNorm(try o.expand(e_cur, 1), p.tail_en, EPS);
        const wn_t = try o.rmsNorm(try o.expand(w_cur, 1), p.tail_ln, EPS);
        const cat = try o.reshape(
            try o.concat(&[_]A{ hn_t, en_t, wn_t }, 2),
            &[2]c_int{ c, 3 * H },
        );
        const gu = try o.reshape(try o.lin(cat, p.tail_gu), &[3]c_int{ c, 1, 4096 });
        const tact = try o.swiglu(gu, 2048);
        const sw = try o.lin(try o.reshape(tact, &[2]c_int{ c, 2048 }), p.tail_down); // [c,H]
        const m2 = try o.astype(try o.add(m, sw), .bfloat16);
        const mn = try o.rmsNorm(m2, p.tail_pfx_norm, EPS);
        const qkv = try o.astype(try o.lin(mn, p.tail_qkv), .float32); // [c,6144]
        const q = try o.reshape(try o.sliceAxis(qkv, 1, 0, H), &[3]c_int{ c, 16, 128 });
        const k = try o.reshape(try o.sliceAxis(qkv, 1, H, 2 * H), &[3]c_int{ c, 16, 128 });
        const v = try o.reshape(try o.sliceAxis(qkv, 1, 2 * H, 3 * H), &[3]c_int{ c, 16, 128 });
        ks[si] = k;
        vs_arr[si] = v;
        var ao: A = undefined;
        if (si == 0) {
            ao = try o.astype(try o.reshape(v, &[2]c_int{ c, H }), .bfloat16);
        } else {
            const n: usize = si + 1;
            const kk = try o.stack(ks[0..n], 1); // [c,n,16,128]
            const vv = try o.stack(vs_arr[0..n], 1);
            var alf = try o.sliceAxis(p.tail_alibi, 1, s_i, s_i + 1); // [16,1,7]
            alf = try o.sliceAxis(alf, 2, 0, @intCast(n)); // [16,1,n]
            alf = try o.reshape(alf, &[2]c_int{ 16, @intCast(n) }); // [16,n]
            // Reference shape: `hd,hjd->hj` then `hj,hjd->hd` per request.
            var ao_rows: [16]A = undefined;
            const nc: usize = @intCast(c);
            if (nc > 16) return error.Unsupported;
            for (0..nc) |r| {
                const q1 = try o.reshape(try o.sliceAxis(q, 0, @intCast(r), @intCast(r + 1)), &[2]c_int{ 16, 128 });
                const k1 = try o.transpose(
                    try o.reshape(try o.sliceAxis(kk, 0, @intCast(r), @intCast(r + 1)), &[3]c_int{ @intCast(n), 16, 128 }),
                    &[3]c_int{ 1, 0, 2 },
                ); // [16,n,128]
                const v1 = try o.transpose(
                    try o.reshape(try o.sliceAxis(vv, 0, @intCast(r), @intCast(r + 1)), &[3]c_int{ @intCast(n), 16, 128 }),
                    &[3]c_int{ 1, 0, 2 },
                );
                const sc = try o.mulConst(try o.einsum("hd,hjd->hj", &[_]A{ q1, k1 }), 0.08838834764831845);
                const pr = try o.softmax(try o.add(sc, alf), 1);
                ao_rows[r] = try o.einsum("hj,hjd->hd", &[_]A{ pr, v1 }); // [16,128]
            }
            const aoh = if (nc == 1)
                try o.reshape(ao_rows[0], &[3]c_int{ 1, 16, 128 })
            else
                try o.stack(ao_rows[0..nc], 0); // [c,16,128]
            ao = try o.astype(try o.reshape(aoh, &[2]c_int{ c, H }), .bfloat16);
        }
        const x = try o.astype(try o.add(m2, try o.lin(ao, p.tail_pfx_o)), .bfloat16);
        // rescore the pass-1 candidates
        const cand_s = try o.reshape(
            try o.sliceAxis(cand, 1, s_i, s_i + 1),
            &[2]c_int{ c, K_CAND },
        ); // [c,1024] i32
        const rows = try o.reshape(
            try o.sliceAxis(cand_rows4, 1, s_i, s_i + 1),
            &[3]c_int{ c, K_CAND, H },
        ); // [c,1024,H] f32
        const sc = try o.reshape(
            try o.matmul(
                rows,
                try o.expand(try o.astype(x, .float32), 2),
            ),
            &[2]c_int{ c, K_CAND },
        );
        const idx = try o.argmax(sc, -1, false); // [c] i32
        const picked = try o.takeAlong(cand_s, try o.expand(idx, 1), 1); // [c,1]
        cur = try o.reshape(picked, &[1]c_int{c});
        toks[si] = cur;
    }
    const tokens = try o.stack(&toks, 1); // [c,7] i32
    o.detach(tokens);
    o.detach(h_raw);
    o.detach(cand);
    if (tr) |t| for (t.items) |e| o.detach(e.x);
    const n_ops = o.n_ops;
    o.deinit();
    return .{ .tokens = tokens, .h_raw = h_raw, .cand = cand, .n_ops = n_ops, .n_ops_backbone = n_ops_backbone };
}

fn blkF32(x: A) !A {
    // Materialize a row-contiguous f32 copy: MLX arrays may be strided views
    // (transpose / reshape-of-transpose outputs), and `data<float>()` ignores
    // the strides. `astype` is a no-op when x is already f32, and `copy`
    // preserves strides, so `contiguous` is required before reading raw data.
    _ = mlx.mlx_array_eval(x);
    var f = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&f, x, .float32, mlx.gpuStream()));
    try mlx.check(mlx.mlx_array_eval(f));
    var y = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_contiguous(&y, f, false, mlx.gpuStream()));
    try mlx.check(mlx.mlx_array_eval(y));
    _ = mlx.mlx_array_free(f);
    return y;
}

test "dspine2 graph: draft matches the dspine2-mlx reference case" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    const case_dir = blk: {
        if (std.c.getenv("DSPINE2_CASE")) |d| break :blk std.mem.span(d);
        break :blk "/private/var/folders/dz/nm8fcym10f19kp7lh6xl9y2h0000gn/T/opencode/dspine2-num/case";
    };
    { // skip when the case was not generated
        var buf: [512]u8 = undefined;
        const path = std.fmt.bufPrint(&buf, "{s}/inputs.safetensors", .{case_dir}) catch return error.SkipZigTest;
        const f = std.Io.Dir.openFileAbsolute(io, path, .{}) catch return error.SkipZigTest;
        f.close(io);
    }
    const ckpt_dir = blk: {
        if (std.c.getenv("DSPINE2_CHECKPOINT")) |d| break :blk std.mem.span(d);
        var dir_buf: [512]u8 = undefined;
        const home = std.c.getenv("HOME") orelse return error.SkipZigTest;
        break :blk std.fmt.bufPrint(&dir_buf, "{s}/.cache/huggingface/hub/models--tencent--Qwen4-35B-A3B-DSpine2-b8/snapshots/52c91fbb36fb9e9e6de6300869b931fd9b18c97e", .{std.mem.span(home)}) catch return error.SkipZigTest;
    };

    const s = mlx.gpuStream();
    var p = try weights_mod.load(io, alloc, s, ckpt_dir);
    defer p.deinit();
    var w = try model_mod.loadWeights(io, alloc, case_dir);
    defer w.deinit();

    // the case uses a 4096-row fake vocabulary: override the checkpoint's shortlist tables
    p.core_ids = w.get("bridge.core_ids").?;
    p.cluster_token_ids = w.get("bridge.cluster_token_ids").?;
    p.cluster_is_novel = w.get("bridge.cluster_is_novel").?;

    var inp: Inputs = .{
        .anc_tok = w.get("anc_tok").?,
        .anc_pos = w.get("anc_pos").?,
        .valid_prev = w.get("valid_prev").?,
        .h_prev = w.get("h_prev").?,
        .aux_prev = w.get("aux_prev").?,
        .qsa_k = undefined,
        .qsa_v = undefined,
        .qsa_sel = undefined,
        .qsa_cnt = undefined,
        .gdn_ssm = undefined,
        .gdn_slot = w.get("gdn_slot").?,
        .gdn_bnd_x = undefined,
        .gdn_bnd_valid = w.get("gdn_bnd_valid").?,
        .emb = w.get("t_emb").?,
        .lm_head = w.get("t_lm_head").?,
        .c = mlx.getShape(w.get("anc_tok").?)[0],
    };
    const c = inp.c;
    for (0..5) |l| {
        var b0: [64]u8 = undefined;
        inp.qsa_k[l] = w.get(try std.fmt.bufPrint(&b0, "qsa_k.{d}", .{l})).?;
        inp.qsa_v[l] = w.get(try std.fmt.bufPrint(&b0, "qsa_v.{d}", .{l})).?;
        inp.qsa_sel[l] = w.get(try std.fmt.bufPrint(&b0, "qsa_sel.{d}", .{l})).?;
        inp.qsa_cnt[l] = w.get(try std.fmt.bufPrint(&b0, "qsa_cnt.{d}", .{l})).?;
    }
    for (0..2) |g| {
        var b0: [64]u8 = undefined;
        inp.gdn_ssm[g] = w.get(try std.fmt.bufPrint(&b0, "gdn_ssm.{d}", .{g})).?;
        inp.gdn_bnd_x[g] = w.get(try std.fmt.bufPrint(&b0, "gdn_bnd_x.{d}", .{g})).?;
    }

    var tr = std.ArrayList(TraceEntry).empty;
    defer {
        for (tr.items) |e| {
            alloc.free(e.name);
            _ = mlx.mlx_array_free(e.x);
        }
        tr.deinit(alloc);
    }
    const out = try draftTrace(alloc, s, &p, inp, &tr);
    defer _ = mlx.mlx_array_free(out.tokens);
    defer _ = mlx.mlx_array_free(out.h_raw);
    defer _ = mlx.mlx_array_free(out.cand);
    std.debug.print("dspine2 graph ops: backbone={d} total={d}\n", .{ out.n_ops_backbone, out.n_ops });
    if (std.c.getenv("DSPINE2_OPS_ONLY") != null) return;
    try mlx.check(mlx.mlx_array_eval(out.tokens));
    const got = mlx.mlx_array_data_int32(out.tokens) orelse return error.MlxArrayDataNull;
    const ref = w.get("ref_tokens").?;
    try mlx.check(mlx.mlx_array_eval(ref));
    const want = mlx.mlx_array_data_int32(ref) orelse return error.MlxArrayDataNull;

    // diagnostics: compare every traced intermediate against the reference
    for (tr.items) |e| {
        var kb: [64]u8 = undefined;
        const key = try std.fmt.bufPrint(&kb, "tr.{s}", .{e.name});
        const refx = w.get(key) orelse continue;
        const xf = try blkF32(e.x);
        defer _ = mlx.mlx_array_free(xf);
        const rf = try blkF32(refx);
        defer _ = mlx.mlx_array_free(rf);
        const sh_g = mlx.getShape(xf);
        const sh_r = mlx.getShape(rf);
        var n: usize = 1;
        for (sh_g) |d| n *= @intCast(d);
        var nr: usize = 1;
        for (sh_r) |d| nr *= @intCast(d);
        if (n != nr) {
            std.debug.print("trace {s}: SIZE got {d} ref {d}\n", .{ e.name, n, nr });
            continue;
        }
        try mlx.check(mlx.mlx_array_eval(xf));
        try mlx.check(mlx.mlx_array_eval(rf));
        const pg = mlx.mlx_array_data_float32(xf) orelse return error.MlxArrayDataNull;
        const pr = mlx.mlx_array_data_float32(rf) orelse return error.MlxArrayDataNull;
        var mx_d: f32 = 0;
        var mean_d: f32 = 0;
        var nans: usize = 0;
        for (0..n) |i| {
            if (std.math.isNan(pg[i]) or std.math.isNan(pr[i])) nans += 1;
            const d = @abs(pg[i] - pr[i]);
            if (d > mx_d) mx_d = d;
            mean_d += d;
        }
        if (mx_d > 1e-6 or nans > 0) {
            std.debug.print("trace {s}: max|d|={e:.4} mean|d|={e:.4} nan={d}\n", .{ e.name, mx_d, mean_d / @as(f32, @floatFromInt(n)), nans });
        }
    }
    {
        try mlx.check(mlx.mlx_array_eval(out.cand));
        const cg = mlx.mlx_array_data_int32(out.cand) orelse return error.MlxArrayDataNull;
        for (0..7) |si| {
            var b0: [32]u8 = undefined;
            const ref_c = w.get(try std.fmt.bufPrint(&b0, "ref_cand.{d}", .{si})).?;
            try mlx.check(mlx.mlx_array_eval(ref_c));
            const cr = mlx.mlx_array_data_int32(ref_c) orelse return error.MlxArrayDataNull;
            // `argpartition` returns an unsorted top-k (its order is an implementation
            // detail), so compare the shortlist as a set: sort both rows first.
            var mism: usize = 0;
            var a_buf: [K_CAND]i32 = undefined;
            var b_buf: [K_CAND]i32 = undefined;
            for (0..@as(usize, @intCast(c))) |r| {
                @memcpy(a_buf[0..], cg[(r * 7 + si) * K_CAND ..][0..K_CAND]);
                @memcpy(b_buf[0..], cr[r * K_CAND ..][0..K_CAND]);
                std.mem.sort(i32, &a_buf, {}, std.sort.asc(i32));
                std.mem.sort(i32, &b_buf, {}, std.sort.asc(i32));
                for (0..K_CAND) |k| {
                    if (a_buf[k] != b_buf[k]) mism += 1;
                }
            }
            std.debug.print("cand step {d} set mismatches: {d}\n", .{ si, mism });
        }
    }


    var bad: usize = 0;
    for (0..@as(usize, @intCast(c * 7))) |i| {
        if (got[i] != want[i]) {
            std.debug.print("dspine2 graph mismatch [{d}][{d}]: got {d} want {d}\n", .{ i / 7, i % 7, got[i], want[i] });
            bad += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 0), bad);
}

test "dspine2 draft bench" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    if (std.c.getenv("DSPINE2_BENCH") == null) return error.SkipZigTest;
    const io_util = @import("../../../../sdk/util/io_util.zig");
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const s = mlx.gpuStream();
    const ckpt_dir = blk: {
        var dir_buf: [512]u8 = undefined;
        const home = std.c.getenv("HOME") orelse return error.SkipZigTest;
        break :blk std.fmt.bufPrint(&dir_buf, "{s}/.cache/huggingface/hub/models--tencent--Qwen4-35B-A3B-DSpine2-b8/snapshots/52c91fbb36fb9e9e6de6300869b931fd9b18c97e", .{std.mem.span(home)}) catch return error.SkipZigTest;
    };
    const c: c_int = if (std.c.getenv("DSPINE2_BENCH_C")) |v| std.fmt.parseInt(c_int, std.mem.span(v), 10) catch 1 else 1;
    const iters: usize = if (std.c.getenv("DSPINE2_BENCH_N")) |v| std.fmt.parseInt(usize, std.mem.span(v), 10) catch 15 else 15;
    const nc: usize = @intCast(c);
    const L: c_int = 64;

    var p = try weights_mod.load(io, alloc, s, ckpt_dir);
    defer p.deinit();

    const mk = struct {
        fn zeros(shape: []const c_int, dt: mlx.mlx_dtype, s_: S) !A {
            var o = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_zeros(&o, shape.ptr, shape.len, dt, s_));
            return o;
        }
        fn host(ptr: *const anyopaque, shape: []const c_int, dt: mlx.mlx_dtype) A {
            return mlx.mlx_array_new_data(ptr, shape.ptr, @intCast(shape.len), dt);
        }
    };

    var owned = std.ArrayList(A).empty;
    defer {
        for (owned.items) |x| _ = mlx.mlx_array_free(x);
        owned.deinit(alloc);
    }
    // Fake target tables (production stamps these pre-gathered on `bind`).
    const V: c_int = @intCast(p.cfg.vocab_size);
    const emb = try mk.zeros(&[_]c_int{ V, H }, .bfloat16, s);
    try owned.append(alloc, emb);
    const lm_head = try mk.zeros(&[_]c_int{ V, H }, .bfloat16, s);
    try owned.append(alloc, lm_head);
    p.emb_core = try mk.zeros(&[_]c_int{ 8192, H }, .bfloat16, s);
    try owned.append(alloc, p.emb_core.?);
    p.lm_core = try mk.zeros(&[_]c_int{ 8192, H }, .bfloat16, s);
    try owned.append(alloc, p.lm_core.?);

    const anc_tok_h = try alloc.alloc(i32, nc);
    defer alloc.free(anc_tok_h);
    const anc_pos_h = try alloc.alloc(i32, nc);
    defer alloc.free(anc_pos_h);
    const valid_h = try alloc.alloc(bool, nc);
    defer alloc.free(valid_h);
    const slot_h = try alloc.alloc(i32, nc);
    defer alloc.free(slot_h);
    const sel_h = try alloc.alloc(i32, nc * 2048);
    defer alloc.free(sel_h);
    const cnt_h = try alloc.alloc(i32, nc);
    defer alloc.free(cnt_h);
    const bv_h = try alloc.alloc(bool, nc * 3);
    defer alloc.free(bv_h);
    for (0..nc) |r| {
        anc_tok_h[r] = @intCast(100 + r * 37);
        anc_pos_h[r] = 1000;
        valid_h[r] = true;
        slot_h[r] = @intCast(r % 8);
        cnt_h[r] = 2048;
        for (0..2048) |k| sel_h[r * 2048 + k] = @intCast((k * 7 + r) % @as(usize, @intCast(L)));
        for (0..3) |j| bv_h[r * 3 + j] = true;
    }
    const anc_tok = mk.host(anc_tok_h.ptr, &[_]c_int{c}, .int32);
    try owned.append(alloc, anc_tok);
    const anc_pos = mk.host(anc_pos_h.ptr, &[_]c_int{c}, .int32);
    try owned.append(alloc, anc_pos);
    const valid_prev = mk.host(valid_h.ptr, &[_]c_int{c}, .bool_);
    try owned.append(alloc, valid_prev);
    const h_prev = try mk.zeros(&[_]c_int{ c, H }, .bfloat16, s);
    try owned.append(alloc, h_prev);
    const aux_prev = try mk.zeros(&[_]c_int{ c, 5, H }, .bfloat16, s);
    try owned.append(alloc, aux_prev);
    var qsa_k: [5]A = undefined;
    var qsa_v: [5]A = undefined;
    var qsa_sel: [5]A = undefined;
    var qsa_cnt: [5]A = undefined;
    for (0..5) |l| {
        qsa_k[l] = try mk.zeros(&[_]c_int{ c, 2048, 2, 256 }, .bfloat16, s);
        try owned.append(alloc, qsa_k[l]);
        qsa_v[l] = try mk.zeros(&[_]c_int{ c, 2048, 2, 256 }, .bfloat16, s);
        try owned.append(alloc, qsa_v[l]);
        qsa_sel[l] = mk.host(sel_h.ptr, &[_]c_int{ c, 2048 }, .int32);
        try owned.append(alloc, qsa_sel[l]);
        qsa_cnt[l] = mk.host(cnt_h.ptr, &[_]c_int{c}, .int32);
        try owned.append(alloc, qsa_cnt[l]);
    }
    var gdn_ssm: [2]A = undefined;
    var gdn_bnd_x: [2]A = undefined;
    for (0..2) |g| {
        gdn_ssm[g] = try mk.zeros(&[_]c_int{ 8, 32, 128, 128 }, .float32, s);
        try owned.append(alloc, gdn_ssm[g]);
        gdn_bnd_x[g] = try mk.zeros(&[_]c_int{ c, 3, H }, .bfloat16, s);
        try owned.append(alloc, gdn_bnd_x[g]);
    }
    const gdn_slot = mk.host(slot_h.ptr, &[_]c_int{c}, .int32);
    try owned.append(alloc, gdn_slot);
    const gdn_bnd_valid = mk.host(bv_h.ptr, &[_]c_int{ c, 3 }, .bool_);
    try owned.append(alloc, gdn_bnd_valid);

    const inp: Inputs = .{
        .anc_tok = anc_tok,
        .anc_pos = anc_pos,
        .valid_prev = valid_prev,
        .h_prev = h_prev,
        .aux_prev = aux_prev,
        .qsa_k = qsa_k,
        .qsa_v = qsa_v,
        .qsa_sel = qsa_sel,
        .qsa_cnt = qsa_cnt,
        .gdn_ssm = gdn_ssm,
        .gdn_slot = gdn_slot,
        .gdn_bnd_x = gdn_bnd_x,
        .gdn_bnd_valid = gdn_bnd_valid,
        .emb = emb,
        .lm_head = lm_head,
        .c = c,
    };

    // Warmup
    for (0..3) |_| {
        const out = try draft(alloc, s, &p, inp);
        try mlx.check(mlx.mlx_array_eval(out.tokens));
        _ = mlx.mlx_array_free(out.tokens);
        _ = mlx.mlx_array_free(out.h_raw);
        _ = mlx.mlx_array_free(out.cand);
    }
    var t_bb = try alloc.alloc(u64, iters);
    defer alloc.free(t_bb);
    var t_sh = try alloc.alloc(u64, iters);
    defer alloc.free(t_sh);
    var t_tl = try alloc.alloc(u64, iters);
    defer alloc.free(t_tl);
    var n_bb: usize = 0;
    var n_all: usize = 0;
    var ph = io_util.Stopwatch.init(io);
    for (0..iters) |i| {
        ph.reset();
        const out = try draft(alloc, s, &p, inp);
        n_bb = out.n_ops_backbone;
        n_all = out.n_ops;
        try mlx.check(mlx.mlx_array_eval(out.h_raw));
        t_bb[i] = ph.read();
        ph.reset();
        try mlx.check(mlx.mlx_array_eval(out.cand));
        t_sh[i] = ph.read();
        ph.reset();
        try mlx.check(mlx.mlx_array_eval(out.tokens));
        t_tl[i] = ph.read();
        _ = mlx.mlx_array_free(out.tokens);
        _ = mlx.mlx_array_free(out.h_raw);
        _ = mlx.mlx_array_free(out.cand);
    }
    std.mem.sort(u64, t_bb, {}, std.sort.asc(u64));
    std.mem.sort(u64, t_sh, {}, std.sort.asc(u64));
    std.mem.sort(u64, t_tl, {}, std.sort.asc(u64));
    const mid = iters / 2;
    const f = struct {
        fn ms(ns: u64) f64 {
            return @as(f64, @floatFromInt(ns)) / 1e6;
        }
    }.ms;
    std.debug.print("dspine2 bench c={d} iters={d} ops backbone={d} total={d} | md_ms backbone={d:.2} shortlist={d:.2} tail={d:.2} sum={d:.2} (min backbone={d:.2} tail={d:.2})\n", .{
        c, iters, n_bb, n_all, f(t_bb[mid]), f(t_sh[mid]), f(t_tl[mid]), f(t_bb[mid] + t_sh[mid] + t_tl[mid]), f(t_bb[0]), f(t_tl[0]),
    });
}

test "dspine2 graph: rank-4 per-slot QSA tables match rank-3 shared tables (c=2 vs two c=1)" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const case_dir = blk: {
        if (std.c.getenv("DSPINE2_CASE")) |d| break :blk std.mem.span(d);
        break :blk "/private/var/folders/dz/nm8fcym10f19kp7lh6xl9y2h0000gn/T/opencode/dspine2-num/case";
    };
    {
        var buf: [512]u8 = undefined;
        const path = std.fmt.bufPrint(&buf, "{s}/inputs.safetensors", .{case_dir}) catch return error.SkipZigTest;
        const f = std.Io.Dir.openFileAbsolute(io, path, .{}) catch return error.SkipZigTest;
        f.close(io);
    }
    const ckpt_dir = blk: {
        if (std.c.getenv("DSPINE2_CHECKPOINT")) |d| break :blk std.mem.span(d);
        var dir_buf: [512]u8 = undefined;
        const home = std.c.getenv("HOME") orelse return error.SkipZigTest;
        break :blk std.fmt.bufPrint(&dir_buf, "{s}/.cache/huggingface/hub/models--tencent--Qwen4-35B-A3B-DSpine2-b8/snapshots/52c91fbb36fb9e9e6de6300869b931fd9b18c97e", .{std.mem.span(home)}) catch return error.SkipZigTest;
    };

    const s = mlx.gpuStream();
    var p = try weights_mod.load(io, alloc, s, ckpt_dir);
    defer p.deinit();
    var w = try model_mod.loadWeights(io, alloc, case_dir);
    defer w.deinit();
    p.core_ids = w.get("bridge.core_ids").?;
    p.cluster_token_ids = w.get("bridge.cluster_token_ids").?;
    p.cluster_is_novel = w.get("bridge.cluster_is_novel").?;

    var arena = Ops.init(alloc, s);
    defer arena.deinit();

    const sl = struct {
        fn f(x: A, from: c_int, to: c_int, s_: S) !A {
            const sh = mlx.getShape(x);
            std.debug.assert(sh.len >= 1 and sh.len <= 8);
            var lo = [8]c_int{ 0, 0, 0, 0, 0, 0, 0, 0 };
            var hi = [8]c_int{ 0, 0, 0, 0, 0, 0, 0, 0 };
            const st = [8]c_int{ 1, 1, 1, 1, 1, 1, 1, 1 };
            for (0..sh.len) |i| hi[i] = sh[i];
            lo[0] = from;
            hi[0] = to;
            var o = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(&o, x, &lo, sh.len, &hi, sh.len, &st, sh.len, s_));
            return o;
        }
    }.f;
    const reg = struct {
        fn f(list: *std.ArrayList(A), alloc_: std.mem.Allocator, a: A) !A {
            try list.append(alloc_, a);
            return a;
        }
    }.f;

    // Per-slot QSA tables: slot 0 = the case table, slot 1 = the same table
    // rolled by one row along the block axis (so cross-slot mixing shows up).
    var tk: [2][5]A = undefined;
    var tv: [2][5]A = undefined;
    for (0..5) |l| {
        var b0: [64]u8 = undefined;
        const k0 = w.get(try std.fmt.bufPrint(&b0, "qsa_k.{d}", .{l})).?;
        const v0 = w.get(try std.fmt.bufPrint(&b0, "qsa_v.{d}", .{l})).?;
        tk[0][l] = k0;
        tv[0][l] = v0;
        tk[1][l] = try arena.concat(&[_]A{ try arena.sliceAxis(k0, 0, 1, 8), try arena.sliceAxis(k0, 0, 0, 1) }, 0);
        tv[1][l] = try arena.concat(&[_]A{ try arena.sliceAxis(v0, 0, 1, 8), try arena.sliceAxis(v0, 0, 0, 1) }, 0);
    }

    var sliced = std.ArrayList(A).empty;
    defer {
        for (sliced.items) |a| _ = mlx.mlx_array_free(a);
        sliced.deinit(alloc);
    }

    const Hn: usize = @intCast(H);
    const Kc: usize = @intCast(K_CAND);
    const single_tok = try alloc.alloc(i32, 2 * 7);
    defer alloc.free(single_tok);
    const single_h = try alloc.alloc(f32, 2 * 7 * Hn);
    defer alloc.free(single_h);
    const single_c = try alloc.alloc(i32, 2 * 7 * Kc);
    defer alloc.free(single_c);

    // ── two c=1 runs: row 0 = original slot 0, row 1 = the same inputs with
    // the rolled QSA tables `tk[1]`/`tv[1]` (both carry qsa_cnt=5 so the table
    // actually participates; a rank-4 slot mix-up would change row 1) ──
    const dup2 = struct {
        fn f(ar: *Ops, x: A) !A {
            return ar.concat(&[_]A{ x, x }, 0);
        }
    }.f;
    var inp_r1: Inputs = undefined;
    for (0..2) |r| {
        const rc: c_int = @intCast(r);
        var inp: Inputs = undefined;
        if (r == 0) {
            inp.anc_tok = try reg(&sliced, alloc, try sl(w.get("anc_tok").?, rc, rc + 1, s));
            inp.anc_pos = try reg(&sliced, alloc, try sl(w.get("anc_pos").?, rc, rc + 1, s));
            inp.valid_prev = try reg(&sliced, alloc, try sl(w.get("valid_prev").?, rc, rc + 1, s));
            inp.h_prev = try reg(&sliced, alloc, try sl(w.get("h_prev").?, rc, rc + 1, s));
            inp.aux_prev = try reg(&sliced, alloc, try sl(w.get("aux_prev").?, rc, rc + 1, s));
        } else {
            inp.anc_tok = inp_r1.anc_tok;
            inp.anc_pos = inp_r1.anc_pos;
            inp.valid_prev = inp_r1.valid_prev;
            inp.h_prev = inp_r1.h_prev;
            inp.aux_prev = inp_r1.aux_prev;
        }
        inp.qsa_k = tk[r];
        inp.qsa_v = tv[r];
        for (0..5) |l| {
            var b0: [64]u8 = undefined;
            if (r == 0) {
                inp.qsa_sel[l] = try reg(&sliced, alloc, try sl(w.get(try std.fmt.bufPrint(&b0, "qsa_sel.{d}", .{l})).?, rc, rc + 1, s));
                inp.qsa_cnt[l] = try reg(&sliced, alloc, try sl(w.get(try std.fmt.bufPrint(&b0, "qsa_cnt.{d}", .{l})).?, rc, rc + 1, s));
            } else {
                inp.qsa_sel[l] = inp_r1.qsa_sel[l];
                inp.qsa_cnt[l] = inp_r1.qsa_cnt[l];
            }
        }
        for (0..2) |g| {
            var b0: [64]u8 = undefined;
            inp.gdn_ssm[g] = w.get(try std.fmt.bufPrint(&b0, "gdn_ssm.{d}", .{g})).?;
            if (r == 0) {
                inp.gdn_bnd_x[g] = try reg(&sliced, alloc, try sl(w.get(try std.fmt.bufPrint(&b0, "gdn_bnd_x.{d}", .{g})).?, rc, rc + 1, s));
            } else {
                inp.gdn_bnd_x[g] = inp_r1.gdn_bnd_x[g];
            }
        }
        if (r == 0) {
            inp.gdn_slot = try reg(&sliced, alloc, try sl(w.get("gdn_slot").?, rc, rc + 1, s));
            inp.gdn_bnd_valid = try reg(&sliced, alloc, try sl(w.get("gdn_bnd_valid").?, rc, rc + 1, s));
        } else {
            inp.gdn_slot = inp_r1.gdn_slot;
            inp.gdn_bnd_valid = inp_r1.gdn_bnd_valid;
        }
        inp.emb = w.get("t_emb").?;
        inp.lm_head = w.get("t_lm_head").?;
        inp.c = 1;
        if (r == 0) inp_r1 = inp;

        const o = try draft(alloc, s, &p, inp);
        try mlx.check(mlx.mlx_array_eval(o.tokens));
        try mlx.check(mlx.mlx_array_eval(o.h_raw));
        try mlx.check(mlx.mlx_array_eval(o.cand));
        const td = mlx.mlx_array_data_int32(o.tokens) orelse return error.MlxArrayDataNull;
        @memcpy(single_tok[r * 7 ..][0..7], td[0..7]);
        const hf = try blkF32(o.h_raw);
        defer _ = mlx.mlx_array_free(hf);
        const hd = mlx.mlx_array_data_float32(hf) orelse return error.MlxArrayDataNull;
        @memcpy(single_h[r * 7 * Hn ..][0 .. 7 * Hn], hd[0 .. 7 * Hn]);
        const cd = mlx.mlx_array_data_int32(o.cand) orelse return error.MlxArrayDataNull;
        @memcpy(single_c[r * 7 * Kc ..][0 .. 7 * Kc], cd[0 .. 7 * Kc]);
        _ = mlx.mlx_array_free(o.tokens);
        _ = mlx.mlx_array_free(o.h_raw);
        _ = mlx.mlx_array_free(o.cand);
    }

    // ── one c=2 run: per-slot pre-gathered rank-4 QSA rows ──
    var inp2: Inputs = undefined;
    inp2.anc_tok = try dup2(&arena, inp_r1.anc_tok);
    inp2.anc_pos = try dup2(&arena, inp_r1.anc_pos);
    inp2.valid_prev = try dup2(&arena, inp_r1.valid_prev);
    inp2.h_prev = try dup2(&arena, inp_r1.h_prev);
    inp2.aux_prev = try dup2(&arena, inp_r1.aux_prev);
    for (0..5) |l| {
        const sel_all = try dup2(&arena, inp_r1.qsa_sel[l]);
        inp2.qsa_sel[l] = sel_all;
        inp2.qsa_cnt[l] = try dup2(&arena, inp_r1.qsa_cnt[l]);
        const sel0 = inp_r1.qsa_sel[l];
        const g0k = try arena.take0(tk[0][l], sel0); // [1,2048,2,256]
        const g1k = try arena.take0(tk[1][l], sel0);
        inp2.qsa_k[l] = try arena.concat(&[_]A{ g0k, g1k }, 0); // [2,2048,2,256]
        const g0v = try arena.take0(tv[0][l], sel0);
        const g1v = try arena.take0(tv[1][l], sel0);
        inp2.qsa_v[l] = try arena.concat(&[_]A{ g0v, g1v }, 0);
    }
    for (0..2) |g| {
        var b0: [64]u8 = undefined;
        inp2.gdn_ssm[g] = w.get(try std.fmt.bufPrint(&b0, "gdn_ssm.{d}", .{g})).?;
        inp2.gdn_bnd_x[g] = try dup2(&arena, inp_r1.gdn_bnd_x[g]);
    }
    inp2.gdn_slot = try dup2(&arena, inp_r1.gdn_slot);
    inp2.gdn_bnd_valid = try dup2(&arena, inp_r1.gdn_bnd_valid);
    inp2.emb = w.get("t_emb").?;
    inp2.lm_head = w.get("t_lm_head").?;
    inp2.c = 2;

    const o2 = try draft(alloc, s, &p, inp2);
    defer _ = mlx.mlx_array_free(o2.tokens);
    defer _ = mlx.mlx_array_free(o2.h_raw);
    defer _ = mlx.mlx_array_free(o2.cand);
    std.debug.print("dspine2 rank-4 test: ops backbone={d} total={d}\n", .{ o2.n_ops_backbone, o2.n_ops });
    try mlx.check(mlx.mlx_array_eval(o2.tokens));
    try mlx.check(mlx.mlx_array_eval(o2.h_raw));
    try mlx.check(mlx.mlx_array_eval(o2.cand));

    const btd = mlx.mlx_array_data_int32(o2.tokens) orelse return error.MlxArrayDataNull;
    var tok_mism: usize = 0;
    for (0..2 * 7) |i| {
        if (btd[i] != single_tok[i]) {
            std.debug.print("rank-4 test token mismatch slot {d} step {d}: batch {d} single {d}\n", .{ i / 7, i % 7, btd[i], single_tok[i] });
            tok_mism += 1;
        }
    }

    const bhf = try blkF32(o2.h_raw);
    defer _ = mlx.mlx_array_free(bhf);
    const bhd = mlx.mlx_array_data_float32(bhf) orelse return error.MlxArrayDataNull;
    var max_d: [2]f32 = .{ 0, 0 };
    for (0..2) |r| {
        var mx: f32 = 0;
        for (0..7 * Hn) |i| {
            const d = @abs(bhd[r * 7 * Hn + i] - single_h[r * 7 * Hn + i]);
            if (d > mx) mx = d;
        }
        max_d[r] = mx;
    }

    const bcd = mlx.mlx_array_data_int32(o2.cand) orelse return error.MlxArrayDataNull;
    // The shortlist is a set; compare set overlap (a sorted rank-wise diff would
    // report O(1024) mismatches for a single boundary candidate swapping).
    var cand_diff: [2]usize = .{ 0, 0 };
    var ab: [Kc]i32 = undefined;
    var bb: [Kc]i32 = undefined;
    for (0..2) |r| {
        for (0..7) |si| {
            @memcpy(ab[0..], bcd[(r * 7 + si) * Kc ..][0..Kc]);
            @memcpy(bb[0..], single_c[(r * 7 + si) * Kc ..][0..Kc]);
            std.mem.sort(i32, &ab, {}, std.sort.asc(i32));
            std.mem.sort(i32, &bb, {}, std.sort.asc(i32));
            var i: usize = 0;
            var j: usize = 0;
            var common: usize = 0;
            while (i < Kc and j < Kc) {
                if (ab[i] < bb[j]) {
                    i += 1;
                } else if (ab[i] > bb[j]) {
                    j += 1;
                } else {
                    common += 1;
                    i += 1;
                    j += 1;
                }
            }
            cand_diff[r] += Kc - common;
        }
    }
    // Negative control: the rolled table must actually change slot 1's output,
    // i.e. the c=2 row 1 is not silently reusing slot 0's table.
    var roll_delta: f32 = 0;
    for (0..7 * Hn) |i| {
        const d = @abs(bhd[1 * 7 * Hn + i] - single_h[0 * 7 * Hn + i]);
        if (d > roll_delta) roll_delta = d;
    }
    // The pass-1 shortlist is taken from bf16 logits: near the 1024th-largest
    // boundary dense bf16 ties make the *set* sensitive to 1-ULP f32 GEMM
    // accumulation differences between batched (M=c*7) and single (M=7) shapes
    // (`cand_diff` is informational; tail tokens and h_raw are the invariants).
    std.debug.print("dspine2 rank-4 test: token mismatches={d} max|dh| slot0={e:.3} slot1={e:.3} roll|dh| slot1-vs-slot0={e:.3} cand shortlist diff slot0={d} slot1={d}\n", .{ tok_mism, max_d[0], max_d[1], roll_delta, cand_diff[0], cand_diff[1] });
    try std.testing.expectEqual(@as(usize, 0), tok_mism);
    try std.testing.expect(max_d[0] < 0.05 and max_d[1] < 0.05);
    try std.testing.expect(roll_delta > 0.01);
}
