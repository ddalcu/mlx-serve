//! DeepSeek-V4.1 (deepseek_v41), served from MLX ops. Its own module beside
//! deepseek_v4: V4.1 shares compressed KV and index keys across layers,
//! prefilters candidate blocks, staggers the hyper-connections (each sublayer
//! collapses with the mix the previous one computed), adds Engram, and has no
//! hash-routed layers. References: DeepSeek's inference/model.py (rev
//! dba1be0a) and mlx-lm's deepseek_v41.py; fixtures from
//! tests/dump_dsv41_fixtures.py.
//!
//! The request's state lives on the model, so one request runs at a time.
//! A chunk runs one layer at a time over all of its spans: each layer's
//! experts are read once per chunk.
const std = @import("std");
const builtin = @import("builtin");
const env = @import("../../env.zig");
const lev = @import("levers.zig");
const kernelSource = @import("../../mlx/kernels.zig").source;
const mlx = @import("../../mlx/ffi.zig");
const resident = @import("../../sdk/weights/resident.zig");
const weights_load = @import("../../sdk/weights/load.zig");
const embedding = @import("../../sdk/blocks/embedding.zig");
const verify_qmm_nax = @import("../../sdk/blocks/linear/verify_qmm_nax.zig");
const gather_qmv = @import("../../sdk/blocks/moe/gather_qmv.zig");
const params = @import("../../sdk/quant/params.zig");
const gguf_kernels = @import("../../sdk/quant/gguf/kernels.zig");
const gather_nax = @import("../../sdk/blocks/moe/gather_qmm_nax.zig");
const log = @import("../../sdk/util/log.zig");
const clampedSwiGLU = @import("../../sdk/blocks/mlp/activations.zig").clampedSwiGLU;
const engram = @import("engram.zig");
const mx_view = @import("mx_view.zig");
const system = @import("../../sdk/util/system.zig");
const crt = @import("../../sdk/util/crt.zig");
const cache_codec = @import("cache_codec.zig");
const cache_abi = @import("../../abi/plugin.zig");
const glm5 = @import("../glm5_next/glm5_next.zig");
const mxfp8_qmv = @import("../../sdk/blocks/qmm/mxfp8_qmv.zig");
const dsv4 = @import("../deepseek_v4/deepseek_v4.zig");
const streamed = @import("../../sdk/weights/streamed.zig");
const dkern = @import("decode/decode.zig");
const device = @import("../../mlx/device.zig");
const world = @import("../../sdk/testing/world.zig");
/// A pack an outside quant plugin reads: its linears and resident banks run on the plugin.
const outside = @import("../../sdk/quant/outside.zig");
/// the embed_pread.zig (the embedding pread): the embedding table read from the pack per lookup.
const ep = @import("prompt/embed_pread.zig");
/// the woa_rows.zig: a wide layer's EXL3 `wo_a` over runs of its spans' rows.
const woa = @import("prompt/woa_rows.zig");
/// What a wide call's MoE does not read, committed behind its routes before the routing barrier waits on them
/// .
const wearly = @import("prompt/wide_early.zig");
/// A wide layer's attention projections' large outputs kept past its teardown, for the next wide layer's to take their
/// buffers back from MLX's cache.
const tkeep = @import("prompt/transient_keep.zig");
const keep_wide = @import("prompt/keep_wide.zig");
/// A wide layer's heads left unroped, their roped last channels apart, read together by the gather's scores
/// .
const qtail = @import("prompt/q_tail.zig");
/// the scratch_attn.zig: a wide layer's attention spans' scores and probabilities in a ring of two
/// per-prompt slots, the gather's launches as their twins, and a full run's heads straight into a run region.
const sat = @import("prompt/scratch_attn.zig");
/// The per-prompt region for a wide layer's streams after its attention (the scratch_x1.zig on
/// scratch.zig).
const sx1 = @import("prompt/scratch_x1.zig");
/// the hc_fuse.zig: a wide layer's hc stages with fewer passes over the stream.
const hcf = @import("prompt/hc_fuse.zig");
/// the wide router's logits as one launch of MLX's fused NAX GEMM body
/// at this machine's tile.
const ggemm = @import("prompt/gate_gemm.zig");
/// the indexer span groups (idx_group.zig): a wide index layer's spans evaluated a group at a time past
/// the bound.
const igroup = @import("prompt/idx_group.zig");
/// the fused Markov chain (markov.zig): the draft's chain in B + 1 launches.
const markov = @import("spec/markov.zig");
/// a round's bonus token's Engram
/// rows read while its draft runs (`engramEarly`).
const edec = @import("decode/engram_decode.zig");
/// the indexer's plain linears and the Engram layers' wkv on the
/// batched gemv twin (every row MLX's M=1 words at any decode width, the weight read once a launch).
const gtwin = @import("decode/gemv_twin.zig");
/// the attn_core.zig: the wide gather's pv at 64 output columns a threadgroup (its text derived at
/// load) and its tensor-op launches three-dimensional, the same words.
const acore = @import("prompt/attn_core.zig");
/// a wide span's attention as one flash
/// kernel (an online softmax; the scores and probabilities never leave a threadgroup), not exact.
const fa = @import("prompt/flash_attn.zig");
/// A prompt chunk's CED replay left to its first reader, dropped when the next chunk replays (exact).
const ced_lazy = @import("prompt/ced_lazy.zig");
/// A prompt pass's last wide layer committed, not waited for (exact).
const pass_async = @import("prompt/pass_async.zig");
/// the moe_pair.zig: a prompt call's fp4 gate and up with `moe_act` in one paired NAX launch.
const mpair = @import("prompt/moe_pair.zig");
/// hc_v2.zig: a resident wide layer's hc in three passes over the stream (`MLX_SERVE_DSV41_PF_HC_V2`).
const hv2 = @import("prompt/hc_v2.zig");
/// moe_tail.zig: a resident wide layer's MoE combine and hc expand in one launch (`MLX_SERVE_DSV41_MOE_TAIL`).
const mtail = @import("prompt/moe_tail.zig");
/// pf_route.zig: a prompt call's routed pairs sorted by a counting sort (`MLX_SERVE_DSV41_PF_MOE_EPI`).
const pfroute = @import("prompt/pf_route.zig");
/// idx_nax.zig: a wide span's indexer scores on the matrix units (`MLX_SERVE_DSV41_PF_IDX_NAX`).
const idx_nax = @import("prompt/idx_nax.zig");
/// fp4_gemm.zig: a prompt call's fp4 routed experts on the staged NAX gather (`MLX_SERVE_DSV41_PF_FP4_GEMM`).
const fp4gemm = @import("prompt/fp4_gemm.zig");
/// pf_int8.zig: a wide pass's trunk projections on int8 tensor ops (`MLX_SERVE_DSV41_PF_INT8`, not lossless).
const pfint8 = @import("prompt/pf_int8.zig");
/// launch fusions, each behind its own default-off switch (`Dsv41Model.fuse`).
const fusion = @import("fuse.zig");
/// Directional ablation (ablation.zig): every write to the residual stream loses the direction of the pass's state.
const abl = @import("ablation.zig");
const Shard = @import("../../sdk/weights/shard.zig").Shard;
const array_util = @import("../../mlx/array.zig");

const A = mlx.mlx_array;
const S = mlx.mlx_stream;
const Config = @import("config.zig").Config;
const Weights = resident.Weights;
pub const QuantParams = params.QuantParams;
const none: A = .{ .ctx = null };

/// Rows one attention span handles: the compressed rows each query gathers
/// are its largest transient ([span, index_topk, head_dim] f32).
pub const SPAN: usize = 256;

/// Threads in a hyper-connection threadgroup before `probeHcThreads` finds what the GPU grants.
const HC_TG: usize = 1024;

/// Rows one MoE call handles: a layer's expert banks stream once per call.
const MOE_ROWS: usize = 8192;
/// `MLX_SERVE_DSV41_PF_PASS_SIZE` (`passSettle`): one MoE call takes every row of a prompt pass, which the engine has
/// already sized to the load's memory (`passRows`).
const PASS_MOE_ROWS: usize = std.math.maxInt(u32);
/// Window rows kept past the window, so a verify chunk can write its rows
/// and still roll back to any prefix.
const RING_SLACK: usize = 16;
/// A prompt chunk replays through the decoder (`cedTail`) only when at least this many of its rows skip it.
const CED_MIN_SKIP: usize = 256;

// ── op scope: every intermediate a forward makes, freed together ──────────

pub const Scope = struct {
    a: std.mem.Allocator,
    s: S,
    items: std.ArrayList(A) = .empty,

    pub fn init(a: std.mem.Allocator, s: S) Scope {
        return .{ .a = a, .s = s };
    }
    pub fn deinit(self: *Scope) void {
        for (self.items.items) |x| _ = mlx.mlx_array_free(x);
        self.items.deinit(self.a);
    }
    pub fn keep(self: *Scope, x: A) !A {
        self.items.append(self.a, x) catch |e| {
            _ = mlx.mlx_array_free(x);
            return e;
        };
        return x;
    }
    pub fn res(self: *Scope, rc: c_int, o: *const A) !A {
        mlx.check(rc) catch |e| {
            _ = mlx.mlx_array_free(o.*);
            return e;
        };
        return self.keep(o.*);
    }
    /// A handle on `x` that outlives the scope (caller frees).
    pub fn out(_: *Scope, x: A) A {
        var o = mlx.mlx_array_new();
        _ = mlx.mlx_array_set(&o, x);
        return o;
    }
    pub fn op1(sc: *Scope, comptime func: anytype, x: A) !A {
        var o = mlx.mlx_array_new();
        return sc.res(func(&o, x, sc.s), &o);
    }
    pub fn op2(sc: *Scope, comptime func: anytype, x: A, y: A) !A {
        var o = mlx.mlx_array_new();
        return sc.res(func(&o, x, y, sc.s), &o);
    }
    pub fn add(sc: *Scope, x: A, y: A) !A {
        return sc.op2(mlx.mlx_add, x, y);
    }
    pub fn sub(sc: *Scope, x: A, y: A) !A {
        return sc.op2(mlx.mlx_subtract, x, y);
    }
    pub fn mul(sc: *Scope, x: A, y: A) !A {
        return sc.op2(mlx.mlx_multiply, x, y);
    }
    pub fn div(sc: *Scope, x: A, y: A) !A {
        return sc.op2(mlx.mlx_divide, x, y);
    }
    pub fn matmul(sc: *Scope, x: A, y: A) !A {
        return sc.op2(mlx.mlx_matmul, x, y);
    }
    pub fn f(sc: *Scope, v: f32) !A {
        return sc.keep(mlx.mlx_array_new_float(v));
    }
    pub fn u(sc: *Scope, v: u32) !A {
        return sc.keep(mlx.mlx_array_new_data(&v, &[_]c_int{}, 0, .uint32));
    }
    pub fn i(sc: *Scope, v: i32) !A {
        return sc.keep(mlx.mlx_array_new_int(v));
    }
    pub fn ints(sc: *Scope, data: []const i32, shape: []const c_int) !A {
        return sc.keep(mlx.mlx_array_new_data(data.ptr, shape.ptr, @intCast(shape.len), .int32));
    }
    pub fn astype(sc: *Scope, x: A, dt: mlx.mlx_dtype) !A {
        if (mlx.mlx_array_dtype(x) == dt) return x;
        var o = mlx.mlx_array_new();
        return sc.res(mlx.mlx_astype(&o, x, dt, sc.s), &o);
    }
    pub fn view(sc: *Scope, x: A, dt: mlx.mlx_dtype) !A {
        var o = mlx.mlx_array_new();
        return sc.res(mlx.mlx_view(&o, x, dt, sc.s), &o);
    }
    pub fn reshape(sc: *Scope, x: A, shape: []const c_int) !A {
        var o = mlx.mlx_array_new();
        return sc.res(mlx.mlx_reshape(&o, x, shape.ptr, shape.len, sc.s), &o);
    }
    pub fn transpose(sc: *Scope, x: A, axes: []const c_int) !A {
        var o = mlx.mlx_array_new();
        return sc.res(mlx.mlx_transpose_axes(&o, x, axes.ptr, axes.len, sc.s), &o);
    }
    pub fn t2(sc: *Scope, x: A) !A {
        return sc.transpose(x, &.{ 1, 0 });
    }
    pub fn broadcast(sc: *Scope, x: A, shape: []const c_int) !A {
        var o = mlx.mlx_array_new();
        return sc.res(mlx.mlx_broadcast_to(&o, x, shape.ptr, shape.len, sc.s), &o);
    }
    pub fn expand(sc: *Scope, x: A, axis: c_int) !A {
        var o = mlx.mlx_array_new();
        return sc.res(mlx.mlx_expand_dims(&o, x, axis, sc.s), &o);
    }
    /// x[..., lo:hi, ...] on one axis (negative axis counts from the end).
    pub fn slice(sc: *Scope, x: A, axis_in: isize, lo: usize, hi: usize) !A {
        const sh = mlx.getShape(x);
        const axis: usize = if (axis_in < 0) @intCast(@as(isize, @intCast(sh.len)) + axis_in) else @intCast(axis_in);
        var start: [8]c_int = @splat(0);
        var stop: [8]c_int = undefined;
        const st: [8]c_int = @splat(1);
        @memcpy(stop[0..sh.len], sh);
        start[axis] = @intCast(lo);
        stop[axis] = @intCast(hi);
        var o = mlx.mlx_array_new();
        return sc.res(mlx.mlx_slice(&o, x, &start, sh.len, &stop, sh.len, &st, sh.len, sc.s), &o);
    }
    pub fn concat(sc: *Scope, xs: []const A, axis: c_int) !A {
        if (xs.len == 1) return xs[0];
        const vec = mlx.mlx_vector_array_new_data(xs.ptr, xs.len);
        defer _ = mlx.mlx_vector_array_free(vec);
        var o = mlx.mlx_array_new();
        return sc.res(mlx.mlx_concatenate_axis(&o, vec, axis, sc.s), &o);
    }
    pub fn stack(sc: *Scope, xs: []const A, axis: c_int) !A {
        const vec = mlx.mlx_vector_array_new_data(xs.ptr, xs.len);
        defer _ = mlx.mlx_vector_array_free(vec);
        var o = mlx.mlx_array_new();
        return sc.res(mlx.mlx_stack_axis(&o, vec, axis, sc.s), &o);
    }
    pub fn take(sc: *Scope, x: A, idx: A, axis: c_int) !A {
        var o = mlx.mlx_array_new();
        return sc.res(mlx.mlx_take_axis(&o, x, idx, axis, sc.s), &o);
    }
    pub fn takeAlong(sc: *Scope, x: A, idx: A, axis: c_int) !A {
        var o = mlx.mlx_array_new();
        return sc.res(mlx.mlx_take_along_axis(&o, x, idx, axis, sc.s), &o);
    }
    pub fn reduce(sc: *Scope, comptime f_: anytype, x: A, axis: c_int, keep_: bool) !A {
        var o = mlx.mlx_array_new();
        return sc.res(f_(&o, x, axis, keep_, sc.s), &o);
    }
    pub fn sum(sc: *Scope, x: A, axis: c_int, keep_: bool) !A {
        return sc.reduce(mlx.mlx_sum_axis, x, axis, keep_);
    }
    pub fn mean(sc: *Scope, x: A, axis: c_int, keep_: bool) !A {
        return sc.reduce(mlx.mlx_mean_axis, x, axis, keep_);
    }
    pub fn max(sc: *Scope, x: A, axis: c_int, keep_: bool) !A {
        return sc.reduce(mlx.mlx_max_axis, x, axis, keep_);
    }
    pub fn argmax(sc: *Scope, x: A, axis: c_int) !A {
        return sc.reduce(mlx.mlx_argmax_axis, x, axis, false);
    }
    pub fn softmax(sc: *Scope, x: A, axis: c_int) !A {
        var o = mlx.mlx_array_new();
        return sc.res(mlx.mlx_softmax_axis(&o, x, axis, true, sc.s), &o);
    }
    /// The first `k` positions of `x` along the last axis, largest first (unordered).
    pub fn topk(sc: *Scope, x: A, k: usize) !A {
        const neg = try sc.op1(mlx.mlx_negative, x);
        var o = mlx.mlx_array_new();
        const part = try sc.res(mlx.mlx_argpartition_axis(&o, neg, @intCast(k - 1), -1, sc.s), &o);
        return sc.slice(part, -1, 0, k);
    }
    pub fn where(sc: *Scope, c: A, x: A, y: A) !A {
        var o = mlx.mlx_array_new();
        return sc.res(mlx.mlx_where(&o, c, x, y, sc.s), &o);
    }
    pub fn rms(sc: *Scope, x: A, w: A, eps: f32) !A {
        var o = mlx.mlx_array_new();
        return sc.res(mlx.mlx_fast_rms_norm(&o, x, w, eps, sc.s), &o);
    }
    pub fn arange(sc: *Scope, lo: usize, hi: usize) !A {
        var o = mlx.mlx_array_new();
        return sc.res(mlx.mlx_arange(&o, @floatFromInt(lo), @floatFromInt(hi), 1, .int32, sc.s), &o);
    }
    pub fn zeros(sc: *Scope, shape: []const c_int, dt: mlx.mlx_dtype) !A {
        var o = mlx.mlx_array_new();
        return sc.res(mlx.mlx_zeros(&o, shape.ptr, shape.len, dt, sc.s), &o);
    }
    pub fn ones(sc: *Scope, shape: []const c_int, dt: mlx.mlx_dtype) !A {
        var o = mlx.mlx_array_new();
        return sc.res(mlx.mlx_ones(&o, shape.ptr, shape.len, dt, sc.s), &o);
    }
    pub fn clip(sc: *Scope, x: A, lo: f32, hi: f32) !A {
        return sc.op2(mlx.mlx_minimum, try sc.op2(mlx.mlx_maximum, x, try sc.f(lo)), try sc.f(hi));
    }
    pub fn sigmoid(sc: *Scope, x: A) !A {
        return sc.op1(mlx.mlx_sigmoid, x);
    }
};

fn dim(x: A, axis: isize) usize {
    const sh = mlx.getShape(x);
    const ax: usize = if (axis < 0) @intCast(@as(isize, @intCast(sh.len)) + axis) else @intCast(axis);
    return @intCast(sh[ax]);
}

fn ci(v: usize) c_int {
    return @intCast(v);
}

// ── weights ──────────────────────────────────────────────────────────────

/// From this many rows a quantized linear dequantizes its weight once and runs the dense matmul: MLX's dense GEMM on
/// the matrix units outruns its quantized one by more than the dequantization costs.
const DENSE_ROWS = 1024;

/// One linear: a plain weight `[out, in]`, or a quantized one whose mode,
/// bits and group size are read off its own geometry.
pub const Lin = struct {
    w: A,
    s: A = none,
    b: A = none,
    qp: QuantParams = .{ .bits = 0, .group_size = 0 },
    /// A weight an outside quant plugin loaded (`w` unset): its table runs the matmul. A grouped one (`wo_a`, the
    /// pack's slices) multiplies `[rows, groups, in]`.
    ext: ?outside.Weight = null,
    pub fn apply(self: *const Lin, sc: *Scope, x: A) !A {
        if (self.ext) |*e| return sc.keep(try e.matmul(x, sc.s));
        if (self.s.ctx == null) return sc.matmul(x, try sc.t2(self.w));
        // Not f32: MLX runs f32 GEMMs on the matrix units as TF32.
        if (mlx.mlx_array_dtype(x) != .float32 and self.denseAt(mlx.mlx_array_size(x) / @as(usize, @intCast(dim(x, -1)))))
            return sc.matmul(x, try sc.t2(try self.dense(sc, mlx.mlx_array_dtype(x))));
        var o = mlx.mlx_array_new();
        return sc.res(mlx.mlx_quantized_matmul(&o, x, self.w, self.s, self.b, true, mlx.mlx_optional_int.some(@intCast(self.qp.group_size)), mlx.mlx_optional_int.some(@intCast(self.qp.bits)), self.qp.mode.cstr(), sc.s), &o);
    }

    /// Whether a call over `n` rows dequantizes the weight for the dense GEMM (`DENSE_ROWS`); `fuse.mxfp8Qmm` keeps
    /// an mxfp8 weight on MLX's quantized matmul.
    pub fn denseAt(self: *const Lin, n: usize) bool {
        return n >= DENSE_ROWS and !fusion.mxfp8Qmm(self.qp.mode);
    }

    /// The weight dequantized to `dt` (lossless for the packs' fp8 and affine codes in bf16).
    pub fn dense(self: *const Lin, sc: *Scope, dt: mlx.mlx_dtype) !A {
        if (self.ext != null) return error.Dsv41OutsideDense;
        var d = mlx.mlx_array_new();
        return sc.res(mlx.mlx_dequantize(&d, self.w, self.s, self.b, mlx.mlx_optional_int.some(@intCast(self.qp.group_size)), mlx.mlx_optional_int.some(@intCast(self.qp.bits)), self.qp.mode.cstr(), .{ .ctx = null }, .{ .value = dt, .has_value = true }, sc.s), &d);
    }

    /// Rows `ids` of the table, dequantized to `dt`.
    fn rows(self: *const Lin, sc: *Scope, ids: A, dt: mlx.mlx_dtype) !A {
        if (self.ext != null) return error.Dsv41OutsideDense;
        if (self.s.ctx == null) return sc.astype(try sc.take(self.w, ids, 0), dt);
        return sc.keep(try embedding.gatherQuantizedRows(sc.s, self.w, self.s, self.b, ids, self.qp.group_size, self.qp.bits, self.qp.mode, none, .{ .value = dt, .has_value = true }));
    }
};

/// One tensor rank's rows `[lo, hi)` of the LM head (`vocabRange`). Its logits cross to the other ranks `rows` wide,
/// the last rank's zero-padded, so every rank's part has one shape.
pub const HeadPart = struct {
    lin: Lin,
    lo: usize,
    hi: usize,
    rows: usize,
    size: usize,
};

/// Rank `rank` of `size`'s rows of a `vocab`-row head: `ceil(vocab / size)` each, the last rank what remains.
pub fn vocabRange(vocab: usize, rank: usize, size: usize) struct { lo: usize, hi: usize, rows: usize } {
    const rows = (vocab + size - 1) / size;
    return .{ .lo = @min(vocab, rank * rows), .hi = @min(vocab, (rank + 1) * rows), .rows = rows };
}

/// This rank's logits `[L, part.rows]` over the normed rows `xn`, in the head's output dtype, zero past `hi`.
pub fn vocabPart(sc: *Scope, part: *const HeadPart, xn: A) !A {
    const y = try part.lin.apply(sc, xn);
    const n = part.hi - part.lo;
    if (n == part.rows) return y;
    return sc.concat(&.{ y, try sc.zeros(&.{ ci(dim(y, 0)), ci(part.rows - n) }, mlx.mlx_array_dtype(y)) }, -1);
}

/// The ranks' parts as an all-gather stacks them, `[size * L, rows]` in rank order, as the logits `[L, vocab]`.
pub fn vocabJoin(sc: *Scope, g: A, size: usize, vocab: usize) !A {
    const rows = dim(g, -1);
    const L = dim(g, 0) / size;
    const t = try sc.transpose(try sc.reshape(g, &.{ ci(size), ci(L), ci(rows) }), &.{ 1, 0, 2 });
    return sc.slice(try sc.reshape(t, &.{ ci(L), ci(size * rows) }), -1, 0, vocab);
}

pub const Hc = struct {
    fn_w: A, // f32 [mix, hc * dim]
    scale: A, // f32 [mix]: scale[0] for pre, [1] post, [2] comb
    base: A, // f32 [mix]
};

/// `wkv` above ratio 1: the kv rows then the gate rows as one linear whose
/// f32 input meets f32 math (scales widened to f32), since pooling runs in f32.
/// An EXL3 pack keeps the gate rows apart (`wgate`): turboexl3 runs each linear.
pub const Comp = struct { wkv: Lin, norm: A, wgate: ?Lin = null };
pub const Idx = struct { wq_b: Lin, weights_proj: Lin, wk: ?Lin, k_norm: A };

/// Stacked routed experts `[E, out, in]`; `gather_qmm` reads them by index.
pub const Bank = struct {
    w: A,
    s: A = none,
    b: A = none,
    qp: QuantParams = .{ .bits = 0, .group_size = 0 },
};

/// `gu`: gate and up concatenated along their output rows at load (same
/// format), so one gather reads both; `gate` and `up` are then unset.
/// `views`: one-expert views of `gu` and `down` that the decode kernels bind
/// in their place (they address experts from the buffer pointer): MLX bills
/// a command buffer for each bound array's size, and a whole bank forced a
/// commit at every kernel.
/// `ext`: banks (w1, w3, w2) an outside quant plugin loaded and runs (the DSpark stages'); the MLX banks are then unset.
/// `scale`: an NVFP4 bank's ModelOpt per-expert globals (`expertScales`), each `[E]` bf16: the gate's on the gate
/// output before the SiLU, the up's on the up output before the clamp, the down's on the routing weight.
pub const Experts = struct { gate: Bank, up: Bank, down: Bank, gu: ?Bank = null, views: ?[2]Bank = null, ext: ?[3]outside.Weight = null, scale: [3]?A = .{ null, null, null } };
pub const Layer = struct {
    attn_norm: A,
    ffn_norm: A,
    q_norm: A,
    kv_norm: A,
    hc_attn: Hc,
    hc_ffn: Hc,
    wq_a: Lin,
    wq_b: Lin,
    wkv: Lin,
    /// Grouped output LoRA as `[o_groups, o_lora_rank, in]` views.
    wo_a: Lin,
    wo_b: Lin,
    sink: A, // f32 [1, heads, 1]
    ratio: u8,
    comp: ?Comp,
    idx: ?Idx,
    gate_w: A, // [E, dim], read in f32 by `GATE_SOURCE`
    gate_bias: A, // f32 [1, E]
    gate_bias_vl: ?A = null, // f32 [1, E]: the bias an image span's rows pick experts by (`noaux_tc_for_vl`)
    top_k: usize,
    shared: [3]Lin, // w1 (gate), w3 (up), w2 (down)
    shared_gu: ?Lin = null, // w1 and w3 as one linear; then shared[0..2] are unset
    q_kv: ?Lin = null, // a trunk layer's wq_a rows then wkv rows; then wq_a and wkv are unset
    experts: Experts,
};

pub const EngramLayer = struct {
    layer: usize,
    wkv: Lin,
    qk: A, // f32 [hc, dim]: q_weight * k_weight
    table: engram.Table,
    /// The held table's codes and scales as GPU buffers (`fuse.wrapHeld`), which the fused wkv gathers from.
    gpu: ?[2]A = null,
};

pub const DsparkW = struct {
    main_proj: Lin,
    main_norm: A,
    norm: A, // the last stage's
    markov_embed: A, // [vocab, rank]
    markov_head: A, // [vocab, rank] in the activation dtype: a draft step reads all of it
    conf: A, // f32 [1, dim + rank]
    /// `MLX_SERVE_DSV41_DRAFT_VOCAB`: what the drafts read in place of the trunk's head and the whole Markov tables;
    /// null: the trunk's head over the whole vocabulary.
    draft: ?DraftHead = null,

    /// The head the drafts read.
    pub fn headFor(self: *const DsparkW, m: *const Dsv41Model) *const Lin {
        const d = if (self.draft) |*x| x else return &m.head;
        return &d.head;
    }
    /// The Markov tables a draft's chain reads: markov_embed (indexed by a draft token) and markov_head (a row a scored
    /// id).
    pub fn markovFor(self: *const DsparkW) struct { emb: A, mh: A } {
        if (self.draft) |*d| if (d.k > 0) return .{ .emb = d.markov_embed, .mh = d.markov_head };
        return .{ .emb = self.markov_embed, .mh = self.markov_head };
    }
};

/// A draft-only head (`DsparkW.draft`): with a vocabulary (`MLX_SERVE_DSV41_DRAFT_VOCAB`, `k` ids) the drafts score
/// only its ids: `head` (the trunk's head's rows) and `markov_head` hold their rows, and a draft token is an id's index
/// in `ids` (ascending, so MLX's argmax keeps the lower id on a tie, as over the whole vocabulary). `markov_embed` is
/// reordered to match: the vocabulary's rows first, then every other id's, so `t1` (any id) enters through `to_draft`
/// and the drafted tokens leave through `ids`. The trunk and the verify read nothing here.
pub const DraftHead = struct {
    head: Lin,
    k: usize = 0,
    /// int32 [k]: the vocabulary, ascending
    ids: A = none,
    /// int32 [vocab]: each id's row in `markov_embed` (under `k` for the vocabulary's ids)
    to_draft: A = none,
    /// [vocab, rank]: markov_embed's rows in `to_draft`'s order
    markov_embed: A = none,
    /// [k, rank]: markov_head's rows of `ids`
    markov_head: A = none,
};

/// A request's draft vocabulary (`State.draft_extra`): the file's ids then `e` ids of the request's prompt outside them
/// (ascending), so a prompt's identifiers and its other languages are draftable. `head` holds the prompt ids' rows of the
/// trunk's head (the drafts score the file's ids through `DraftHead.head`, these through it); the tables are
/// `DraftHead`'s over all `k` ids. Arrays owned here.
pub const DraftExtra = struct {
    e: usize,
    k: usize,
    head: Lin,
    ids: A,
    to_draft: A,
    markov_embed: A,
    markov_head: A,
    pub fn deinit(self: *DraftExtra) void {
        for ([_]A{ self.head.w, self.head.s, self.head.b, self.ids, self.to_draft, self.markov_embed, self.markov_head }) |x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(x);
        };
        self.* = undefined;
    }
};

/// The ids a draft scores and the tables its chain reads them through (`draftSetOf`).
pub const DraftSet = struct { k: usize, ids: A, to_draft: A, emb: A, mh: A };

/// The draft vocabulary of a draft on `st` (its request's, else the file's; null: every id, as for a sampled request's
/// state). A batched draft passes no state: the file's.
pub fn draftSetOf(ds: *const DsparkW, st: ?*const State) ?DraftSet {
    const dv = if (ds.draft) |*d| d else return null;
    if (dv.k == 0) return null;
    if (st) |s| if (s.draft_whole) return null;
    logOnce(&draft_vocab_logged, lev.line(.DRAFT_VOCAB) ++ ": the DSpark drafts score their vocabulary's ids alone\n");
    if (st) |s| if (s.draft_extra) |*x| return .{ .k = x.k, .ids = x.ids, .to_draft = x.to_draft, .emb = x.markov_embed, .mh = x.markov_head };
    return .{ .k = dv.k, .ids = dv.ids, .to_draft = dv.to_draft, .emb = dv.markov_embed, .mh = dv.markov_head };
}

/// Rope as MLX `fast_rope` periods (`1 / inv_freq`), and their negation
/// for the inverse rotation.
pub const Rope = struct { fwd: A, inv: A };

pub const Dsv41Model = struct {
    gpa: std.mem.Allocator,
    s: S,
    cfg: Config,
    act: mlx.mlx_dtype,
    embed: Lin,
    /// the embedding rows read from the pack at each lookup (`embed` unset).
    embed_tab: ?ep.Table = null,
    head: Lin,
    norm: A,
    /// The trunk, then the DSpark stages.
    layers: []Layer,
    n_layers: usize,
    vocab: usize,
    n_mtp: usize = 0,
    ds_block: usize = 0,
    /// `MLX_SERVE_DSV41_SPEC_SYNC`: the next round's draft, queued behind the last verify (`syncRound`), until
    /// `dsparkDraft` collects it.
    ds_next: ?DraftAhead = null,
    /// `MLX_SERVE_DSV41_SPEC_ENGRAM_AHEAD`: the collected draft's verify rows' Engram kv (`engAheadLaunch`), until the
    /// verify built on that draft takes it (`spanInAt`) and `dsparkBeginWith` lets it go (`extendIds`' drop of a
    /// queued draft keeps it: it belongs to a draft already collected).
    eng_next: ?EngNext = null,
    /// Host ns this round spent building the next round's draft (`syncRound`) less what the last round spent on this
    /// round's (`dsparkDraft`'s collect): `takeRoundShiftMs` gives a round the time its own draft and verify took.
    ds_shift_ns: i64 = 0,
    /// Rows per attention span (tests narrow it to drive several spans).
    span: usize = SPAN,
    /// Rows per MoE call: spans whose rows fit are routed and run together.
    moe_rows: usize = MOE_ROWS,
    /// `MLX_SERVE_DSV41_PF_PASS_SIZE` serves this load (`passSettle`): the MoE takes a pass's rows in one call; with
    /// every Engram table held (`pass_no_lead`) a prompt chunk runs as one pass, no lead (`extendCold`).
    pass_plan: bool = false,
    pass_no_lead: bool = false,
    /// CED: the decoder's first layer (`cedSplit`), the fewest rows a replaying chunk skips, and how much has
    /// replayed.
    ced_split: ?usize = null,
    ced_min_skip: usize = CED_MIN_SKIP,
    ced_stats: struct { chunks: u64 = 0, skipped: u64 = 0, encode_chunks: u64 = 0, encode_rows: u64 = 0 } = .{},
    /// Threads per threadgroup of the hc kernels, all four alike so the wide and decode-width stages sum in one order.
    hc_tg: usize = HC_TG,
    /// Threads per top-k threadgroup (`probeTopkThreads`); the picks are the same at any width.
    topk_tg: usize = 1024,
    /// Bytes per indexer score block (tests narrow it to drive several).
    /// Test-only: named intermediates of a one-span forward.
    trace: ?*Trace = null,
    /// Test-only: skip the QAT round-trips (the reference's plain-math mode).
    qat_off: bool = false,
    /// The routed experts from a streamed bank (`sdk/weights/streamed.zig`); null = the in-memory banks.
    streamed: ?streamed.Routed = null,
    /// The pack's routed experts live in a streamed bank: the trunk loads none (`InitOpts.streamed_experts`).
    streamed_experts: bool = false,
    dspark: ?DsparkW = null,
    hash: ?engram.Hash = null,
    token_map: []u32 = &.{},
    engrams: []EngramLayer = &.{},
    /// `MLX_SERVE_DSV41_ENGRAM_GPU_IDS`: the hash's constants on the GPU, where the switch serves (`engram_ids.settle`).
    engram_ids: ?dkern.engram_ids.Ctx = null,
    /// `MLX_SERVE_DSV41_ENGRAM_KV_CACHE`: the decode row's Engram partials kept on the GPU (`engram_ids.settle`).
    kvc: ?dkern.engram_kvc.Cache = null,
    /// The request's prompt, whose later chunks' Engram rows are read while an earlier one runs.
    prompt: []u32 = &.{},
    ahead: ?*engram.Prefetch = null,
    /// The rows the next call brings when this module cut a chunk itself (`extendCold`): what the read-ahead reads.
    next_rows: ?usize = null,
    rope_plain: Rope,
    rope_yarn: Rope,
    attn_dec_kernel: mlx.mlx_fast_metal_kernel,
    attn_split_kernel: mlx.mlx_fast_metal_kernel,
    attn_merge_kernel: mlx.mlx_fast_metal_kernel,
    attn_softmax_kernel: mlx.mlx_fast_metal_kernel,
    /// The wide attention core on the matrix units (`attnGather`); null without them.
    attn_gather: ?GatherAttn = null,
    /// The f16 core (`attnWide`) may take a prompt-attention call no lossless core takes (`attnCore`); set at load
    /// from MLX_SERVE_DSV41_ATTN_F16 (`attnF16At`): on NAX only when named on.
    attn_f16: bool = true,
    idx_score_kernel: mlx.mlx_fast_metal_kernel,
    idx_tile_kernel: mlx.mlx_fast_metal_kernel,
    /// Multi-row NAX indexer scorer (`IDX_NAX_SOURCE`); null without NAX.
    idx_nax_kernel: ?mlx.mlx_fast_metal_kernel = null,
    gate_kernel: mlx.mlx_fast_metal_kernel,
    topk_kernel: mlx.mlx_fast_metal_kernel,
    dense_f32x_kernel: mlx.mlx_fast_metal_kernel,
    route_kernel: mlx.mlx_fast_metal_kernel,
    hc_mix_kernel: mlx.mlx_fast_metal_kernel,
    hc_norm_kernel: mlx.mlx_fast_metal_kernel,
    hc_stage_kernel: mlx.mlx_fast_metal_kernel,
    hc_stage_x_kernel: mlx.mlx_fast_metal_kernel,
    hc_split_kernel: mlx.mlx_fast_metal_kernel,
    rope_kernel: mlx.mlx_fast_metal_kernel,
    /// The query tail: `rope_kernel`'s roped channels alone.
    rope_tail_only_kernel: mlx.mlx_fast_metal_kernel,
    kv_row_kernel: mlx.mlx_fast_metal_kernel,
    engram_kernel: mlx.mlx_fast_metal_kernel,
    moe_gu_kernel: mlx.mlx_fast_metal_kernel,
    moe_dn_kernel: mlx.mlx_fast_metal_kernel,
    moe_act_kernel: mlx.mlx_fast_metal_kernel,
    moe_combine_kernel: mlx.mlx_fast_metal_kernel,
    /// The fused decode kernels (`decode/`).
    dec: Dec = .{},
    /// One-token decode's routed-gather input indices (what `gather_qmm` builds
    /// from an arange per call otherwise): gate/up `[1, k]` zeros, down `[1, k]` 0..k-1.
    lhs_gu: A = none,
    lhs_dn: A = none,
    /// `qat` per kind, compiled at init (null: the op chain).
    /// Per trunk layer: its decode-width stretches compiled (`Region`).
    regions: []LayerRegions = &.{},
    /// Arrays made at load (casts, reshapes, stacks); freed in `deinit`.
    owned: std.ArrayList(A) = .empty,
    /// The NVFP4 banks the load served as MXFP4 (`mxView`).
    view: mx_view.Tally = .{},
    /// `MLX_SERVE_DSV41_PF_INT8`'s int8 trunk weights, made at load from its plan (`pfint8.trunkLoad`); freed in `deinit`.
    trunk8: pfint8.Table = .{},
    /// The outside quant plugin that reads the pack's weights (`InitOpts.quant`), while `init` runs.
    quant: ?*const outside.Format = null,
    /// Every weight it loaded, released in `deinit`.
    quant_weights: std.ArrayList(outside.Weight) = .empty,
    dec_state: ?State = null,
    pair: ?Pair = null,
    /// This process's slice of every expert (`cfg.moe_intermediate_size` is already its width).
    tp: ?Shard = null,
    /// How the tensor sums carry their parts (`TpSumMode`): rank 0's choice on every rank.
    tp_sum: TpSumMode = .auto,
    /// Tensor parallel: this rank's rows of the LM head (`vocabRange`). Every rank projects
    /// its part of each step's logits and the parts are gathered (`headLogits`); rank 0 still holds the whole head.
    head_part: ?HeadPart = null,
    /// Tensor parallel: every rank holds its slice of the DSpark stages and its rows of the Markov head, and drafts with
    /// rank 0 (`InitOpts.draft_shard`).
    draft_shard: bool = false,
    /// `moeFused`'s unit expand at rows 1..`dkern.max_rows` (`.pre` the zero stream), made once at load.
    tp_units: [dkern.max_rows]Split = undefined,
    /// `dec_state`'s identity: a snapshot names the state it was taken of. Set from `gens` whenever `dec_state` is
    /// replaced, so a state parked by its slot and swapped back in keeps its own.
    state_gen: u64 = 0,
    gens: u64 = 0,
    ds_conf_thr: f32 = -std.math.inf(f32),
    /// The adaptive verify policy reads each draft's confidence; otherwise only a finite `ds_conf_thr` does.
    ds_want_conf: bool = false,
    ds_prof: ?dsv4.DsparkProfile = null,
    ds_prof_head_ns: u64 = 0,
    ds_prof_comp_sync_ns: u64 = 0,
    /// The last draft's time, host sync included (`DsparkProfile`).
    ds_draft_ns: u64 = 0,
    /// `MLX_SERVE_DSV41_EXACT` (`Exact`), read at load.
    exact: Exact = .{},
    /// The launch fusions switched on (`fuse.zig`), read at load.
    fuse: fusion.Fuse = .{},
    /// Exact verify calls that ran off the owner's kernel (`exactMiss`), and the ops that did (one bit an op).
    exact_misses: u64 = 0,
    exact_miss_ops: u16 = 0,
    /// A pair worker exact serves anyway: the gate's single-process worker (`decode/exact_test.zig`), whose host is
    /// the test itself. A real pair's processes do not agree on the setting, so exact leaves them alone.
    exact_pair_ok: bool = false,
    /// The serial sampler's suppress mask `[V]` bool (the engine's `Transformer.suppress_mask`, not owned), set by the
    /// engine before a DSpark round: an exact greedy accept masks the same ids. None: no mask.
    suppress: A = none,
    /// The directional ablation of the pass being built (`abl.ablate`): its state's, set by the pass's entry
    /// (`extendIds`, `draftGraph`, `extendBatched`, `dsparkDraftBatched`) and put back at its exit; null = none.
    ablation: ?abl.Ablation = null,
    /// Calibration: the stream entering each layer of every prompt pass (`abl.StreamTap`), the plugin's; null = none.
    stream_tap: ?*abl.StreamTap = null,

    fn dropAhead(self: *Dsv41Model) void {
        if (self.ahead) |a| a.finish();
        self.ahead = null;
    }

    /// A queued draft (`ds_next`) no round collected: waited for, so nothing queued after it runs beside it, and let go.
    fn dropEngNext(self: *Dsv41Model) void {
        const e = &(self.eng_next orelse return);
        for (&e.kv) |*x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(x.*);
            x.* = none;
        };
        self.eng_next = null;
    }

    fn dropNext(self: *Dsv41Model) void {
        const a = &(self.ds_next orelse return);
        evalAll(&a.ev) catch {};
        // its host time goes to the round that drops it (`takeRoundShiftMs`)
        self.ds_shift_ns -= @intCast(a.launch_ns);
        a.deinit();
        self.ds_next = null;
    }

    pub fn deinit(self: *Dsv41Model) void {
        // scratch_x1.zig: the prompt's regions let go with the model.
        sx1.releaseAll();
        self.trunk8.deinit(self.gpa);
        self.dropNext();
        self.dropEngNext();
        if (self.dec_state) |*st| st.deinit();
        self.dropAhead();
        self.gpa.free(self.prompt);
        for (self.engrams) |*e| {
            fusion.unwrap(e);
            e.table.close();
        }
        if (self.embed_tab) |*t| t.close();
        if (self.engram_ids) |*c| c.deinit();
        if (self.kvc) |*c| c.deinit();
        self.gpa.free(self.engrams);
        self.gpa.free(self.token_map);
        for (self.owned.items) |x| _ = mlx.mlx_array_free(x);
        self.owned.deinit(self.gpa);
        self.gpa.free(self.layers);
        _ = mlx.mlx_fast_metal_kernel_free(self.attn_dec_kernel);
        _ = mlx.mlx_fast_metal_kernel_free(self.attn_split_kernel);
        _ = mlx.mlx_fast_metal_kernel_free(self.attn_merge_kernel);
        _ = mlx.mlx_fast_metal_kernel_free(self.attn_softmax_kernel);
        sat.releaseAll();
        if (self.attn_gather) |*g| g.deinit();
        _ = mlx.mlx_fast_metal_kernel_free(self.idx_score_kernel);
        _ = mlx.mlx_fast_metal_kernel_free(self.idx_tile_kernel);
        if (self.idx_nax_kernel) |k| _ = mlx.mlx_fast_metal_kernel_free(k);
        _ = mlx.mlx_fast_metal_kernel_free(self.gate_kernel);
        _ = mlx.mlx_fast_metal_kernel_free(self.route_kernel);
        _ = mlx.mlx_fast_metal_kernel_free(self.hc_mix_kernel);
        _ = mlx.mlx_fast_metal_kernel_free(self.topk_kernel);
        _ = mlx.mlx_fast_metal_kernel_free(self.dense_f32x_kernel);
        _ = mlx.mlx_fast_metal_kernel_free(self.hc_norm_kernel);
        _ = mlx.mlx_fast_metal_kernel_free(self.hc_stage_kernel);
        _ = mlx.mlx_fast_metal_kernel_free(self.hc_stage_x_kernel);
        _ = mlx.mlx_fast_metal_kernel_free(self.hc_split_kernel);
        _ = mlx.mlx_fast_metal_kernel_free(self.moe_gu_kernel);
        _ = mlx.mlx_fast_metal_kernel_free(self.moe_dn_kernel);
        _ = mlx.mlx_fast_metal_kernel_free(self.moe_act_kernel);
        _ = mlx.mlx_fast_metal_kernel_free(self.moe_combine_kernel);
        _ = mlx.mlx_fast_metal_kernel_free(self.rope_kernel);
        _ = mlx.mlx_fast_metal_kernel_free(self.rope_tail_only_kernel);
        _ = mlx.mlx_fast_metal_kernel_free(self.kv_row_kernel);
        _ = mlx.mlx_fast_metal_kernel_free(self.engram_kernel);
        self.dec.deinit();
        gtwin.deinit();
        self.freeQuant();
        freeRegions(self);
        self.gpa.destroy(self);
    }

    fn freeQuant(self: *Dsv41Model) void {
        for (self.quant_weights.items) |*x| x.deinit();
        self.quant_weights.deinit(self.gpa);
    }

    /// Whether the model holds the whole head (a tensor split's other ranks hold only their rows, `head_part`).
    pub fn hasHead(self: *const Dsv41Model) bool {
        return self.head.w.ctx != null or self.head.ext != null;
    }

    pub fn own(self: *Dsv41Model, x: A) !A {
        self.owned.append(self.gpa, x) catch |e| {
            _ = mlx.mlx_array_free(x);
            return e;
        };
        return x;
    }

    /// How many of `ids` are image span positions.
    pub fn imageRows(self: *const Dsv41Model, ids: []const u32) usize {
        return if (self.cfg.image_token_id == 0) 0 else std.mem.count(u32, ids, &.{self.cfg.image_token_id});
    }

    /// A token's Engram id; an image span's positions take no part in an n-gram. Without the request's image
    /// rows the image token is text, as in the reference's text-only forward.
    fn compressedId(self: *const Dsv41Model, t: u32, images: bool) u32 {
        if (images and self.cfg.image_token_id != 0 and t == self.cfg.image_token_id) return engram.Hash.DEAD;
        return if (t < self.token_map.len) self.token_map[t] else 0;
    }

    pub fn held(self: *const Dsv41Model, li: usize) bool {
        const p = self.pair orelse return true;
        return p.holds(li);
    }

    fn isKvSource(self: *const Dsv41Model, l: usize) bool {
        return l < self.n_layers and (self.cfg.dsv41_kv_sources >> @intCast(l)) & 1 != 0;
    }
    fn isIndexSource(self: *const Dsv41Model, l: usize) bool {
        return l < self.n_layers and (self.cfg.dsv41_index_sources >> @intCast(l)) & 1 != 0;
    }
    fn ratio(self: *const Dsv41Model, l: usize) usize {
        return if (l < self.n_layers) self.cfg.dsv4_compress_ratios[l] else 0;
    }
    /// The latest layer at or above `l` that matches `pred` (config parse
    /// proved one exists wherever a compressed layer asks).
    fn latest(self: *const Dsv41Model, l: usize, comptime pred: fn (*const Dsv41Model, usize) bool) usize {
        var j = l + 1;
        while (j > 0) : (j -= 1) {
            if (pred(self, j - 1)) return j - 1;
        }
        unreachable;
    }
    fn isOwner(self: *const Dsv41Model, l: usize) bool {
        return self.isKvSource(l) and self.isIndexSource(l);
    }
    fn dsparkTarget(self: *const Dsv41Model, l: usize) ?usize {
        for (self.cfg.dsv4_dspark_target_layers[0..self.cfg.dsv4_n_dspark_target_layers], 0..) |t, k| {
            if (t == l) return k;
        }
        return null;
    }
};

/// CED (the tech report's causal encoder-decoder): the decoder's first layer, when the layout has one. Every layer from
/// the last KV source on reads ratio-1 rows, so a prefill chunk runs them over its last `sliding_window` rows only.
/// Engram layers must sit in the encoder and the DSpark targets in the decoder, where the rows they read exist.
/// The fused decode kernels a layer's rows (up to `dkern.max_rows`) take where they serve the shapes and formats; a null
/// kernel keeps today's chain for its stretch.
pub const Dec = struct {
    in_proj: ?dkern.in_proj.Kernels = null,
    idx_score: ?dkern.idx_score.Kernels = null,
    topk: ?dkern.topk.Kernels = null,
    wq_b: ?mlx.mlx_fast_metal_kernel = null,
    /// `wq_b` that also writes the window ring (`MLX_SERVE_DSV41_FUSE_WQB_RING`).
    wq_b_ring: ?mlx.mlx_fast_metal_kernel = null,
    attn: ?mlx.mlx_fast_metal_kernel = null,
    /// `attn` on its shape-cut kernel (`MLX_SERVE_DSV41_ATTN_DEC`), NAX only; `attn_tile_logged` once it served.
    attn_tile: ?mlx.mlx_fast_metal_kernel = null,
    attn_tile_logged: bool = false,
    /// The splits' merge and wo_a's plain GEMV (`MLX_SERVE_DSV41_WOA_PLAIN`); `woa_plain_logged` once it served.
    woa_plain: ?dkern.woa_plain.Kernels = null,
    woa_plain_logged: bool = false,
    wo_a: ?mlx.mlx_fast_metal_kernel = null,
    /// `wo_a`'s arrival counter, zeroed once and shared by every layer's launch.
    wo_a_counter: A = none,
    ffn_in: ?dkern.ffn_in.Kernels = null,
    moe_up: ?dkern.moe_up.Kernel = null,
    moe_fp4: ?dkern.moe_fp4.Kernels = null,
    moe_down: ?mlx.mlx_fast_metal_kernel = null,
    /// `dkern.moe_down.probe`'s output rows a threadgroup on this GPU.
    moe_down_rb: usize = 0,
    /// The `MLX_SERVE_DSV41_FUSE_*` switches that have served a layer, each logged once (`engaged`).
    engaged: u8 = 0,

    fn init(gpa: std.mem.Allocator, cfg: *const Config) !Dec {
        const nax = device.naxAvailable();
        // Without NAX the affine moe_up / moe_down lose to today's MoE kernels at every row count.
        var d: Dec = .{ .in_proj = try dkern.in_proj.Kernels.build(), .idx_score = try dkern.idx_score.build(), .topk = try dkern.topk.Kernels.build(), .wq_b = try dkern.wq_b.build(), .wq_b_ring = try dkern.wq_b.buildRing(), .attn = if (nax) try dkern.attn.build() else null, .attn_tile = if (nax) try dkern.attn.buildTile() else null, .woa_plain = try dkern.woa_plain.build(), .wo_a = try dkern.wo_a.build(), .wo_a_counter = dkern.wo_a.newCounter(), .ffn_in = try dkern.ffn_in.build(), .moe_up = if (nax) try dkern.moe_up.build(cfg.dsv4_swiglu_limit) else null, .moe_fp4 = try dkern.moe_fp4.build(cfg.dsv4_swiglu_limit), .moe_down = if (nax) try dkern.moe_down.build() else null };
        errdefer d.deinit();
        try dkern.topk.probe(gpa, &d.topk.?, mlx.gpuStream());
        if (d.moe_down) |kd| d.moe_down_rb = dkern.moe_down.probe(gpa, kd, cfg.moe_intermediate_size, cfg.hidden_size) catch |e| blk: {
            if (e != error.Declined) return e;
            _ = mlx.mlx_fast_metal_kernel_free(kd);
            d.moe_down = null;
            break :blk 0;
        };
        return d;
    }

    pub fn deinit(d: *Dec) void {
        if (d.in_proj) |k| k.deinit();
        if (d.idx_score) |*k| k.deinit();
        if (d.topk) |*k| k.deinit();
        if (d.moe_up) |k| k.deinit();
        if (d.moe_fp4) |k| k.deinit();
        if (d.woa_plain) |k| k.deinit();
        if (d.ffn_in) |k| dkern.ffn_in.free(k);
        inline for (.{ d.wq_b, d.wq_b_ring, d.attn, d.attn_tile, d.wo_a, d.moe_down }) |k| if (k) |kern| {
            _ = mlx.mlx_fast_metal_kernel_free(kern);
        };
        if (d.wo_a_counter.ctx != null) _ = mlx.mlx_array_free(d.wo_a_counter);
        d.* = .{};
    }
};

pub fn cedSplit(c: *const Config) ?usize {
    if (!c.has_sliding_window or c.sliding_window == 0 or c.dsv41_kv_sources == 0) return null;
    const n: usize = c.num_hidden_layers;
    const split: usize = 63 - @clz(c.dsv41_kv_sources);
    if (split == 0 or split >= n or n > c.dsv4_compress_ratios.len) return null;
    for (split..n) |l| if (c.dsv4_compress_ratios[l] != 1) return null;
    for (c.dsv41_engram_layers[0..c.dsv41_n_engram_layers]) |l| if (l >= split) return null;
    for (c.dsv4_dspark_target_layers[0..c.dsv4_n_dspark_target_layers]) |l| if (l < split) return null;
    return split;
}

/// `MLX_SERVE_DSV41_HEAD8=0` serves a dense LM head as the pack ships it instead of requantizing it to 8-bit.
pub fn head8Wanted() bool {
    return head8From(lev.get(.HEAD8));
}

fn head8From(v: ?[*:0]const u8) bool {
    return v == null or v.?[0] != '0';
}

/// `MLX_SERVE_DSV41_EXACT=1`: a DSpark verify row runs the kernels a plain step runs, so a greedy drafted request emits
/// plain decode's tokens bit for bit, whatever the round schedule; plain decode itself is untouched. Copy verifies are
/// cut to the decode-width rows (`maxVerifyDrafts`). One owner gives every decode op its kernel (`decode/plan.zig`
/// `kernelFor`): under exact a verify row takes the plain step's kernel and plan, or an R-row plan a standing test
/// holds to the one-row launch; a fused kernel that declines a verify is a counted miss (`exactMiss`). Without NAX the
/// tail runs a row at a time (`exactServes`, `blockFusedRows`). A load exact cannot serve is refused (`exactDeclines`).
/// The parts are all on when exact is; only the gate (`decode/exact_test.zig`, `DSV41_EXACT_GATE_BATCHED`) leaves
/// some on the served launches, to measure each one. `argmax` serves every greedy accept; `tail` the non-NAX path.
pub const Exact = struct {
    /// Asked, and served by the load (`init` refuses a load it cannot serve).
    on: bool = false,
    /// Settled at load: a GPU without NAX, whose verify tail runs a row at a time (`blockFusedRows`).
    whole_row: bool = false,
    /// Each verify row's attention, attn_out and FFN as the plain step at its position runs them (`blockFusedRows`).
    tail: bool = true,
    /// Each row's Engram projection on its own (`engramRows`).
    engram: bool = true,
    /// Each row's final collapse, norm and LM head on its own (`headRows`).
    head: bool = true,
    /// The greedy accept masks the ids the serial sampler masks (`Dsv41Model.suppress`).
    argmax: bool = true,
    /// `MLX_SERVE_DSV41_EXACT=solo`: every request on the model ticks alone, whatever company it has. Nothing batches
    /// its decode, and its DSpark slots keep drafting instead of yielding to the plain batch, so each request's tokens
    /// are its solo plain decode's at any load (`exactSolo`). Off: exact covers one request at a time.
    solo: bool = false,
};

pub fn exactWanted() Exact {
    return exactFrom(lev.get(.EXACT));
}

/// `MLX_SERVE_DSV41_EXACT`: unset, empty or `0` off; `solo` on and solo; any other value on.
fn exactFrom(v: ?[*:0]const u8) Exact {
    const t = std.mem.trim(u8, std.mem.span(v orelse return .{}), " ");
    if (t.len == 0 or std.mem.eql(u8, t, "0")) return .{};
    return .{ .on = true, .solo = std.mem.eql(u8, t, "solo") };
}

/// `e` with the parts named in `parts` (a comma list of tail, engram, head, argmax) left on the batched kernels: the
/// gate's `DSV41_EXACT_GATE_BATCHED`, to measure what each part contributes.
pub fn exactBatched(e: Exact, parts: ?[*:0]const u8) Exact {
    var out = e;
    var it = std.mem.tokenizeScalar(u8, std.mem.span(parts orelse return out), ',');
    while (it.next()) |part| inline for (.{ "tail", "engram", "head", "argmax" }) |name| {
        if (std.mem.eql(u8, std.mem.trim(u8, part, " "), name)) @field(out, name) = false;
    };
    return out;
}

test "dsv41 exact: MLX_SERVE_DSV41_EXACT values" {
    try std.testing.expect(!exactFrom(null).on);
    try std.testing.expect(!exactFrom("").on);
    try std.testing.expect(!exactFrom("0").on);
    try std.testing.expect(exactFrom("1").on and !exactFrom("1").solo);
    try std.testing.expect(exactFrom("solo").on and exactFrom("solo").solo);
    const b = exactBatched(exactFrom("1"), "head, argmax");
    try std.testing.expect(b.on and b.tail and b.engram and !b.head and !b.argmax);
}

/// The expert stream's shim's one-row-kernel launch (csrc/dsv41_row_qmv.inc), on the macOS graphs that compile the
/// shims (as `host/plugin_host_impl.zig`'s `shims`); elsewhere `rowQmv` declines and exact runs each row's projection
/// on its own.
const row_qmv_shim: ?type = if (builtin.os.tag == .macos) struct {
    extern "c" fn dsv41_row_qmv(res: *A, x: A, w: A, scales: A, biases: A, group_size: c_int, bits: c_int, mode: [*:0]const u8, s: mlx.mlx_stream) c_int;
    extern "c" fn dsv41_alloc_last_error() [*:0]const u8;
} else null;

/// `l` over up to 16 rows `x` (`[M, K]`, or `[B, M, K]` against a grouped `[B, N, K']`) on MLX's own one-row kernel
/// (csrc/dsv41_row_qmv.inc): every row bit-equal to `l.apply` of that row alone. Null where it does not apply (a dense
/// or f32 linear, a width off the kernel's block, more rows).
pub fn rowQmv(sc: *Scope, l: *const Lin, x: A) !?A {
    const shim = row_qmv_shim orelse return null;
    if (l.s.ctx == null or mlx.mlx_array_dtype(x) != .bfloat16 or !mlx.streamIsGpu(sc.s)) return null;
    const mode = l.qp.mode;
    if (!((mode == .affine and l.qp.bits == 8) or (mode == .mxfp8 and l.qp.bits == 8 and l.qp.group_size == 32))) return null;
    // The kernel the one-row call takes reads bf16 affine scales and biases, e8m0 (uint8) mxfp8 scales, packed uint32.
    if (mlx.mlx_array_dtype(l.w) != .uint32) return null;
    if (mode == .affine and (mlx.mlx_array_dtype(l.s) != .bfloat16 or l.b.ctx == null or mlx.mlx_array_dtype(l.b) != .bfloat16)) return null;
    if (mode == .mxfp8 and (mlx.mlx_array_dtype(l.s) != .uint8 or l.b.ctx != null)) return null;
    if (dim(x, -2) > 16 or @mod(dim(x, -1), 256) != 0) return null;
    // The shim's shapes: x [M, K] against w [N, K'], or x [B, M, K] against a grouped w [B, N, K'].
    const xn = mlx.mlx_array_ndim(x);
    const wn = mlx.mlx_array_ndim(l.w);
    if (!((xn == 2 and wn == 2) or (xn == 3 and wn == 3 and dim(x, 0) == dim(l.w, 0)))) return null;
    var o = mlx.mlx_array_new();
    if (shim.dsv41_row_qmv(&o, x, l.w, l.s, l.b, @intCast(l.qp.group_size), @intCast(l.qp.bits), mode.cstr(), sc.s) != 0) {
        log.warn("deepseek_v41: dsv41_row_qmv: {s}\n", .{shim.dsv41_alloc_last_error()});
        _ = mlx.mlx_array_free(o);
        return error.Dsv41RowQmv;
    }
    return try sc.keep(o);
}

/// Whether exact's whole-row path serves `m` as it stands (a GPU without NAX, `Exact.whole_row`): every verify row
/// takes `blockFusedRows`, with no streamed bank, tensor split or pair (`exactRows`).
pub fn exactServes(m: *const Dsv41Model) bool {
    return m.exact.whole_row and exactRows(m, true, 1);
}

/// Whether `m` keeps every request solo under exact (`Exact.solo`): the scheduler batches none of its decode and its
/// DSpark slots never yield to company (`spec/dspark_group.zig` `exactSolo`).
pub fn exactSolo(m: *const Dsv41Model) bool {
    return exactServes(m) and m.exact.solo;
}

/// Whether a call of `rows` rows is an EXACT verify: an armed verify (`verify`) within the decode-width rows on a
/// model whose load serves exact, resident and unsplit (a pair only as the gate's own worker, `exact_pair_ok`).
pub fn exactRows(m: *const Dsv41Model, verify: bool, rows: usize) bool {
    if (!verify or !m.exact.on or rows < 1 or rows > dkern.max_rows) return false;
    return m.streamed == null and m.tp == null and (m.pair == null or m.exact_pair_ok);
}

/// What the kernel owner (`decode/plan.zig`) reads of `m`: the GPU family and whether the load armed the Engram's
/// slot kernel; `gpu_ids` a plain step whose Engram ids the GPU hashes.
pub fn planFacts(m: *const Dsv41Model, gpu_ids: bool) dkern.plan.Facts {
    return .{ .nax = device.naxAvailable(), .engram_slots = m.engram_ids != null, .gpu_ids = gpu_ids };
}

/// The owner's kernel for `op` over a call of `rows` rows (`dkern.plan.kernelFor`), `verify` an armed verify's. The
/// gate's `DSV41_EXACT_GATE_BATCHED` leaves a part (`Exact`) on the served launches, to measure it.
pub fn kernelAt(m: *const Dsv41Model, op: dkern.plan.Op, rows: usize, verify: bool) dkern.plan.Kernel {
    const part = switch (op) {
        .engram => m.exact.engram,
        .head => m.exact.head,
        .attention, .wo_a, .wo_b, .moe => !m.exact.whole_row or m.exact.tail,
        else => true,
    };
    return dkern.plan.kernelFor(planFacts(m, false), op, rows, part and exactRows(m, verify, rows));
}

/// Whether a call site whose launch takes the call's rows serves the owner's answer for `op`.
fn rowsServe(m: *const Dsv41Model, op: dkern.plan.Op, rows: usize, verify: bool) bool {
    return dkern.plan.rowsServe(kernelAt(m, op, rows, verify), rows);
}

/// Why the load `m` (its stream `s`, `opts`) cannot serve exact, or null: every verify row must run the fused decode
/// kernels its plain step runs, so a load whose rows another process runs (a pair, a tensor split), whose experts
/// stream (their blocks never enter `blockFused`), whose weights an outside plugin holds (no MLX arrays for the
/// one-row kernels), or whose layers or GPU the fused kernels do not serve is refused at load, on NAX and without.
fn exactDeclines(m: *const Dsv41Model, s: S, opts: InitOpts) ?[]const u8 {
    if (comptime builtin.os.tag != .macos) return "not an Apple GPU";
    if (!mlx.streamIsGpu(s)) return "not on the GPU";
    if (!device.naxAvailable() and device.deviceGeneration().gen < 15) return "a GPU before the M3 generation";
    if (m.act != .bfloat16) return "activations not bf16";
    if (opts.tp != null) return "a tensor split";
    if (opts.pair != null and !opts.exact_pair_ok) return "a pair split";
    if (opts.streamed_experts) return "streamed experts";
    if (opts.quant != null) return "an outside quant plugin's weights";
    if (m.dec.in_proj == null or m.dec.wq_b == null) return "the fused decode kernels did not build";
    return exactLayersDecline(m);
}

/// The reason a held trunk layer's formats keep it off the fused decode kernels at verify width (q_kv, wq_b, the
/// indexer's wq_b and weights_proj, the compressor), or null when every one serves.
fn exactLayersDecline(m: *const Dsv41Model) ?[]const u8 {
    for (0..m.n_layers) |li| {
        if (!m.held(li)) continue;
        const ly = &m.layers[li];
        if (dkern.in_proj.planRows(m, ly, 2) == null) return "a layer's q_kv, weights_proj or compressor format (in_proj)";
        if (!dkern.wq_b.servesLayer(m, ly)) return "a layer's wq_b format (wq_b)";
        if (ly.experts.gate.qp.mode == .gguf) return "a layer's GGUF routed experts (no exact rows test covers ffnDecodeGguf)";
    }
    return null;
}

/// Logs `name`, its switch's engage line (`levers.line`), the first time the switch (`bit`) serves a layer, so a served
/// log shows the arm engaged.
fn engaged(m: *Dsv41Model, bit: u3, name: []const u8) void {
    const b = @as(u8, 1) << bit;
    if (m.dec.engaged & b != 0) return;
    m.dec.engaged |= b;
    log.info("{s}\n", .{name});
}

/// An EXACT verify's `op` at layer `li` ran off the kernel the owner gave it (a fused kernel declined the call):
/// counted, and logged the first time an op misses. The gates assert none.
fn exactMiss(m: *Dsv41Model, li: usize, op: dkern.plan.Op) void {
    m.exact_misses += 1;
    const bit = @as(u16, 1) << @intFromEnum(op);
    if (m.exact_miss_ops & bit != 0) return;
    m.exact_miss_ops |= bit;
    log.warn("deepseek_v41: an exact verify's {t} at layer {d} ran off its plain step's kernel (a fused kernel declined it): that round may differ from plain decode\n", .{ op, li });
}

/// `exactMiss` where a call of `rows` rows is an EXACT verify of more than one row: at one row a verify runs every
/// fallback its plain step runs.
fn exactMissAt(m: *Dsv41Model, li: usize, op: dkern.plan.Op, verify: bool, rows: usize) void {
    if (rows > 1 and exactRows(m, verify, rows)) exactMiss(m, li, op);
}

/// The Markov head `[vocab, rank]` in the activation dtype: whole, or under a sharded draft this rank's rows of it
/// (`vocabRange`, as `head_part`).
fn markovHead(m: *Dsv41Model, w: *Weights, in_dim: usize, comptime base: []const u8, args: anytype) !A {
    const whole = try ownDense(m, w, in_dim, base, args, m.act);
    const p = if (m.draft_shard) m.head_part.? else return whole;
    const rows = try ownRows(m, whole, p.lo, p.hi, true);
    release(m, w, whole);
    const l = try getLin(m, w, in_dim, base, args);
    inline for (.{ "w", "s", "b" }) |f| release(m, w, @field(l, f));
    return rows;
}

/// Rank `t`'s rows of the head `l` (`vocabRange`): views of `l` when `keep_whole` (rank 0, whose DSpark drafts read the
/// whole head), else owned copies with `l` released, requantized to 8-bit when `head_8bit` and `l` is dense, as rank
/// 0's whole head is (affine groups run along a row, so a row's codes are the same either way).
fn headPart(m: *Dsv41Model, w: *Weights, l: Lin, t: Shard, keep_whole: bool, head_8bit: bool) !HeadPart {
    const r = vocabRange(m.vocab, t.rank, t.size);
    if (r.lo >= r.hi) return error.Dsv41VocabSplit;
    var p = l;
    inline for (.{ "w", "s", "b" }) |f| if (@field(l, f).ctx != null) {
        @field(p, f) = try ownRows(m, @field(l, f), r.lo, r.hi, !keep_whole);
    };
    if (!keep_whole) {
        inline for (.{ "w", "s", "b" }) |f| release(m, w, @field(l, f));
        if (p.s.ctx == null and head_8bit) p = try quantizeLin(m, w, p, 8, 64);
    }
    return .{ .lin = p, .lo = r.lo, .hi = r.hi, .rows = r.rows, .size = t.size };
}

/// Rows `[lo, hi)` of the 2-D `x`, evaluated and owned by `m`: a view of `x`, or with `copy` a buffer of its own.
fn ownRows(m: *Dsv41Model, x: A, lo: usize, hi: usize, copy: bool) !A {
    const sh = mlx.getShape(x);
    const start = [_]c_int{ ci(lo), 0 };
    const stop = [_]c_int{ ci(hi), sh[1] };
    const strides = [_]c_int{ 1, 1 };
    var v = mlx.mlx_array_new();
    mlx.check(mlx.mlx_slice(&v, x, &start, 2, &stop, 2, &strides, 2, m.s)) catch |e| {
        _ = mlx.mlx_array_free(v);
        return e;
    };
    const o = if (copy) blk: {
        defer _ = mlx.mlx_array_free(v);
        break :blk try array_util.materializedOwnedCopy(m.s, v);
    } else v;
    _ = try m.own(o);
    try mlx.check(mlx.mlx_array_eval(o));
    return o;
}

var ced_env: ?bool = null;
/// `MLX_SERVE_DSV41_CED=0` keeps every prefill chunk on the full forward.
pub fn cedEnabled() bool {
    if (ced_env == null) {
        const v = lev.get(.CED);
        ced_env = v == null or v.?[0] != '0';
    }
    return ced_env.?;
}

/// The test world's reset (`src/tests.zig` calls it before every test): the latched CED read and the engagement
/// counters tests read, as a fresh process holds them.
pub fn testReset() void {
    ced_env = null;
    inline for (.{ &rope_pairs_calls, &rms_rows_calls, &kv_rows_calls, &comp_bf16_count, &comp_pass_count, &idx_pass_count, &router_bf16_count, &eng_ahead_served, &eng_ahead_launched, &eng_ahead_taken, &draft_pos_once_runs, &stage_fused_runs, &fp4gemm.launches, &pfroute.served }) |a| a.store(0, .monotonic);
    for (&core_calls) |*a| a.store(0, .monotonic);
    ced_hc_passes.store(0, .monotonic);
    fp4gemm.bk32_launches.store(0, .monotonic);
    fp4gemm.tok_launches.store(0, .monotonic);
    sync_rounds.store(0, .monotonic);
    sync_collects.store(0, .monotonic);
    fusion.engaged = .{};
    // The precision and stack switches the levers latch, read again from the restored variables.
    lev.refresh();
}

pub fn resetCedEnvForTest() void {
    ced_env = null;
}

/// The rows of a chunk the decoder runs over (its last `sliding_window`) when the chunk replays: last-row logits
/// only, no verify block, no pair, and at least `ced_min_skip` rows to skip. A chunk that does not replay runs the
/// full forward, its window continuing from the rows the last replay wrote.
fn cedTail(m: *const Dsv41Model, st: *const State, L: usize, want: Want) ?usize {
    if (m.ced_split == null or want != .last or m.pair != null or st.verify != null) return null;
    const w: usize = m.cfg.sliding_window;
    const min_rows = if (st.decoder_stale) w else w + m.ced_min_skip;
    if (L < min_rows or !cedEnabled()) return null;
    return w;
}

const NameBuf = [192]u8;

const Trace = struct {
    gpa: std.mem.Allocator,
    items: std.ArrayList(struct { name: []u8, arr: A }) = .empty,

    fn put(self: *Trace, comptime fmt: []const u8, args: anytype, x: A) !void {
        var o = mlx.mlx_array_new();
        _ = mlx.mlx_array_set(&o, x);
        try self.items.append(self.gpa, .{ .name = try std.fmt.allocPrint(self.gpa, fmt, args), .arr = o });
    }

    fn deinit(self: *Trace) void {
        for (self.items.items) |it| {
            self.gpa.free(it.name);
            _ = mlx.mlx_array_free(it.arr);
        }
        self.items.deinit(self.gpa);
    }
};

fn getW(w: *const Weights, comptime fmt: []const u8, args: anytype) !A {
    var buf: NameBuf = undefined;
    const name = std.fmt.bufPrint(&buf, fmt, args) catch return error.NameTooLong;
    return w.get(name) orelse {
        log.err("deepseek_v41: missing weight {s}\n", .{name});
        return error.MissingWeight;
    };
}

fn getOpt(w: *const Weights, comptime fmt: []const u8, args: anytype) ?A {
    var buf: NameBuf = undefined;
    const name = std.fmt.bufPrint(&buf, fmt, args) catch return null;
    return w.get(name);
}

fn getLin(m: *Dsv41Model, w: *const Weights, in_dim: usize, comptime base: []const u8, args: anytype) !Lin {
    if (m.quant != null and getOpt(w, base ++ ".weight", args) == null) if (try outsideLin(m, base, args, in_dim)) |l| return l;
    const wt = try getW(w, base ++ ".weight", args);
    const sc = getOpt(w, base ++ ".scales", args) orelse return .{ .w = wt };
    // A `--mlx-gguf` set's routed experts stay raw ggml blocks beside their type sentinel (`sdk/quant/gguf`).
    if (gguf_kernels.infoOf(wt, sc) != null) return .{ .w = wt, .s = sc, .qp = .{ .bits = 0, .group_size = 0, .mode = .gguf } };
    const bi = getOpt(w, base ++ ".biases", args) orelse none;
    const qp = params.quantParamsFromGeometry(wt, sc, bi.ctx != null, @intCast(in_dim)) orelse {
        var buf: NameBuf = undefined;
        log.err("deepseek_v41: {s} has a quantized layout this build does not read\n", .{std.fmt.bufPrint(&buf, base, args) catch base});
        return error.Dsv41QuantGeometry;
    };
    return .{ .w = wt, .s = sc, .b = bi, .qp = qp };
}

/// `base` through the pack's outside quant plugin; null where it stores no such weight.
fn outsideLin(m: *Dsv41Model, comptime base: []const u8, args: anytype, in_dim: usize) !?Lin {
    var buf: NameBuf = undefined;
    const name = std.fmt.bufPrint(&buf, base, args) catch return error.NameTooLong;
    const x = (try m.quant.?.tensor(name, @intCast(in_dim))) orelse return null;
    try keepQuant(m, x);
    return .{ .w = none, .ext = x };
}

fn keepQuant(m: *Dsv41Model, x: outside.Weight) !void {
    m.quant_weights.append(m.gpa, x) catch |e| {
        var y = x;
        y.deinit();
        return e;
    };
}

/// The routed experts `base` as one bank through the pack's outside quant plugin; null without one, or where it
/// stores none.
fn outsideBank(m: *Dsv41Model, comptime base: []const u8, li: usize, in_dim: usize) !?outside.Weight {
    const q = m.quant orelse return null;
    var buf: NameBuf = undefined;
    const name = std.fmt.bufPrint(&buf, base, .{li}) catch return error.NameTooLong;
    const x = (try q.bank(name, @intCast(in_dim))) orelse return null;
    try keepQuant(m, x);
    return x;
}

/// A plain f16 weight (an outside plugin's pack keeps its unquantized linears f16) in the activation dtype, so its
/// matmul stays in it; the map's f16 copy released.
fn actLin(m: *Dsv41Model, w: *Weights, l: Lin) !Lin {
    if (m.quant == null or l.ext != null or l.s.ctx != null or mlx.mlx_array_dtype(l.w) != .float16 or m.act == .float16) return l;
    const out: Lin = .{ .w = try ownCast(m, l.w, m.act) };
    release(m, w, l.w);
    return out;
}
/// A dense weight that an mxfp8 code plus e8m0 scale per 32 columns holds
/// exactly (fp8 blocks a converter widened to bf16) as that pair, half the
/// bytes; null when any value would move.
fn exactMxfp8(s: S, w: A) !?[2]A {
    if (mlx.mlx_array_ndim(w) != 2 or @mod(dim(w, -1), 32) != 0) return null;
    var qv = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(qv);
    try mlx.check(mlx.mlx_quantize(&qv, w, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "mxfp8", none, s));
    var q = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(q);
    try mlx.check(mlx.mlx_vector_array_get(&q, qv, 0));
    var sc = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(sc);
    try mlx.check(mlx.mlx_vector_array_get(&sc, qv, 1));
    var d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(d);
    try mlx.check(mlx.mlx_dequantize(&d, q, sc, none, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "mxfp8", none, .{ .value = mlx.mlx_array_dtype(w), .has_value = true }, s));
    var eq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(eq);
    try mlx.check(mlx.mlx_array_equal(&eq, d, w, false, s));
    try mlx.check(mlx.mlx_array_eval(eq));
    var same: bool = false;
    try mlx.check(mlx.mlx_array_item_bool(&same, eq));
    if (!same) {
        _ = mlx.mlx_array_free(q);
        _ = mlx.mlx_array_free(sc);
        return null;
    }
    const pair = [_]A{ q, sc };
    try evalAll(&pair);
    return pair;
}

/// `l` (dense) as affine `bits` over groups of `gs`, the dense weight released.
fn quantizeLin(m: *Dsv41Model, w: *Weights, l: Lin, bits: u32, gs: u32) !Lin {
    var qv = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(qv);
    try mlx.check(mlx.mlx_quantize(&qv, l.w, mlx.mlx_optional_int.some(@intCast(gs)), mlx.mlx_optional_int.some(@intCast(bits)), "affine", none, m.s));
    var t: [3]A = undefined;
    for (&t, 0..) |*a, i| {
        var o = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&o, qv, i));
        a.* = try m.own(o);
    }
    try evalAll(&t);
    release(m, w, l.w);
    return .{ .w = t[0], .s = t[1], .b = t[2], .qp = .{ .bits = bits, .group_size = gs } };
}

/// The token ids of a draft vocabulary file (decimal, whitespace or comma separated), ascending and unique, each under
/// `vocab`. The caller frees them.
pub fn parseDraftVocab(gpa: std.mem.Allocator, text: []const u8, vocab: usize) ![]i32 {
    var ids: std.ArrayList(i32) = .empty;
    errdefer ids.deinit(gpa);
    var it = std.mem.tokenizeAny(u8, text, " \t\r\n,");
    while (it.next()) |t| {
        const v = std.fmt.parseInt(u32, t, 10) catch return error.Dsv41DraftVocabSyntax;
        if (v >= vocab) return error.Dsv41DraftVocabRange;
        try ids.append(gpa, @intCast(v));
    }
    std.mem.sort(i32, ids.items, {}, std.sort.asc(i32));
    var n: usize = 0;
    for (ids.items) |v| {
        if (n > 0 and ids.items[n - 1] == v) continue;
        ids.items[n] = v;
        n += 1;
    }
    ids.shrinkRetainingCapacity(n);
    return ids.toOwnedSlice(gpa);
}

/// Each id's row in the reordered markov_embed of a draft vocabulary `ids` (ascending): the vocabulary's ids take rows
/// 0..k in order, every other id the rows after them in order. `perm` gets the inverse (row -> id). Both `vocab` long.
pub fn draftOrder(ids: []const i32, to_draft: []i32, perm: []i32) void {
    var in_set: usize = 0;
    var rest: usize = ids.len;
    for (to_draft, 0..) |*o, v| {
        if (in_set < ids.len and ids[in_set] == @as(i32, @intCast(v))) {
            o.* = @intCast(in_set);
            in_set += 1;
        } else {
            o.* = @intCast(rest);
            rest += 1;
        }
        perm[@intCast(o.*)] = @intCast(v);
    }
}

/// `draftOrder` for a vocabulary `list` in any order (distinct ids): row r of `list[r]`, every other id after them in
/// order. `to_draft` starts as scratch.
pub fn draftOrderOf(list: []const i32, to_draft: []i32, perm: []i32) void {
    const none_row: i32 = -1;
    @memset(to_draft, none_row);
    for (list, 0..) |v, r| to_draft[@intCast(v)] = @intCast(r);
    var rest: usize = list.len;
    for (to_draft, 0..) |*o, v| {
        if (o.* == none_row) {
            o.* = @intCast(rest);
            rest += 1;
        }
        perm[@intCast(o.*)] = @intCast(v);
    }
}

/// `MLX_SERVE_DSV41_DRAFT_VOCAB`'s prompt ids (`MLX_SERVE_DSV41_DRAFT_VOCAB_PROMPT`, on unless 0), read per request.
pub fn draftPromptWanted() bool {
    return lev.onUnlessZero(.DRAFT_VOCAB_PROMPT);
}

/// The most prompt ids a request adds to a draft vocabulary (its most frequent; billed at this bound).
pub const draft_prompt_max: usize = 16384;
/// A request's prompt ids come in whole buckets of this many (the rest the lowest ids outside the vocabulary): the fused
/// Markov chain compiles one kernel set per vocabulary size (`markov.warm`, at load for the first `draft_prompt_warm`
/// buckets), and takes a size that is a multiple of 4 only.
pub const draft_prompt_bucket: usize = 512;
pub const draft_prompt_warm: usize = 2;

/// `ids` (distinct, under `vocab`) grown to a multiple of `quantum` ids, the lowest ids outside them first (at most
/// `vocab` in all); `taken` (vocab long) marks `ids` and is updated.
fn padIds(gpa: std.mem.Allocator, ids: *std.ArrayList(i32), taken: []bool, quantum: usize) !void {
    const want = @min(taken.len, std.mem.alignForward(usize, ids.items.len, quantum));
    var v: usize = 0;
    while (ids.items.len < want and v < taken.len) : (v += 1) {
        if (taken[v]) continue;
        taken[v] = true;
        try ids.append(gpa, @intCast(v));
    }
}

/// `MLX_SERVE_DSV41_DRAFT_VOCAB`: `st`'s draft vocabulary for a request whose prompt is `prompt`, the file's ids then
/// the prompt's other ids (its `draft_prompt_max` most frequent), made before the request's first round; a draft queued
/// on `st` from the tables before is dropped. Without a vocabulary file, or with the prompt ids off, the file's alone.
/// A sampled request (`greedy` false) drafts over every id (`State.draft_whole`), so its drafts, q and tokens are
/// those of the model without the vocabulary.
pub fn draftPromptVocab(m: *Dsv41Model, st: *State, prompt: []const u32, greedy: bool) !void {
    draftVocabMode(m, st, greedy);
    const ds = &(m.dspark orelse return);
    if (!greedy) {
        if (ds.draft) |*d| if (d.k > 0) logOnce(&draft_whole_logged, "[dsv41] MLX_SERVE_DSV41_DRAFT_VOCAB: a sampled request drafts every id (the draft vocabulary serves greedy requests)\n");
        return;
    }
    const dv = &(ds.draft orelse return);
    if (dv.k == 0 or !draftPromptWanted() or m.head.ext != null or m.head.w.ctx == null) return;
    const V = m.vocab;
    const gpa = m.gpa;
    const in_set = (mlx.mlx_array_data_int32(dv.ids) orelse return error.NoData)[0..dv.k];
    const counts = try gpa.alloc(u32, V);
    defer gpa.free(counts);
    @memset(counts, 0);
    for (prompt) |t| if (t < V) {
        counts[t] +|= 1;
    };
    for (in_set) |v| counts[@intCast(v)] = 0;
    var extra: std.ArrayList(i32) = .empty;
    defer extra.deinit(gpa);
    for (counts, 0..) |c, v| if (c > 0) try extra.append(gpa, @intCast(v));
    if (extra.items.len == 0) return;
    if (extra.items.len > draft_prompt_max) {
        const ByCount = struct {
            c: []const u32,
            fn more(ctx: @This(), x: i32, y: i32) bool {
                const cx = ctx.c[@intCast(x)];
                const cy = ctx.c[@intCast(y)];
                return cx > cy or (cx == cy and x < y);
            }
        };
        std.mem.sort(i32, extra.items, ByCount{ .c = counts }, ByCount.more);
        extra.shrinkRetainingCapacity(draft_prompt_max);
    }
    // Whole buckets (`draft_prompt_bucket`), so the fused chain takes the size and has compiled it.
    {
        const taken = try gpa.alloc(bool, V);
        defer gpa.free(taken);
        @memset(taken, false);
        for (in_set) |v| taken[@intCast(v)] = true;
        for (extra.items) |v| taken[@intCast(v)] = true;
        try padIds(gpa, &extra, taken, draft_prompt_bucket);
    }
    std.mem.sort(i32, extra.items, {}, std.sort.asc(i32));
    const e = extra.items.len;
    const k = dv.k + e;
    const list = try gpa.alloc(i32, k);
    defer gpa.free(list);
    @memcpy(list[0..dv.k], in_set);
    @memcpy(list[dv.k..], extra.items);
    const to_draft = try gpa.alloc(i32, V);
    defer gpa.free(to_draft);
    const perm = try gpa.alloc(i32, V);
    defer gpa.free(perm);
    draftOrderOf(list, to_draft, perm);
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    const xi = try sc.ints(extra.items, &.{ci(e)});
    var x: DraftExtra = .{ .e = e, .k = k, .head = .{ .w = none, .qp = m.head.qp }, .ids = none, .to_draft = none, .markov_embed = none, .markov_head = none };
    errdefer x.deinit();
    x.ids = sc.out(try sc.ints(list, &.{ci(k)}));
    x.to_draft = sc.out(try sc.ints(to_draft, &.{ci(V)}));
    x.markov_embed = sc.out(try rowMajor(&sc, try sc.take(ds.markov_embed, try sc.ints(perm, &.{ci(V)}), 0)));
    x.markov_head = sc.out(try rowMajor(&sc, try sc.concat(&.{ dv.markov_head, try sc.take(ds.markov_head, xi, 0) }, 0)));
    x.head.w = sc.out(try rowMajor(&sc, try sc.take(m.head.w, xi, 0)));
    if (m.head.s.ctx != null) x.head.s = sc.out(try rowMajor(&sc, try sc.take(m.head.s, xi, 0)));
    if (m.head.b.ctx != null) x.head.b = sc.out(try rowMajor(&sc, try sc.take(m.head.b, xi, 0)));
    var ev = [_]A{ x.ids, x.to_draft, x.markov_embed, x.markov_head, x.head.w, x.head.s, x.head.b };
    var n_ev: usize = 0;
    for (ev) |a| if (a.ctx != null) {
        ev[n_ev] = a;
        n_ev += 1;
    };
    try evalAll(ev[0..n_ev]);
    st.draft_extra = x;
    if (!draft_prompt_logged.swap(true, .monotonic)) log.info(lev.line(.DRAFT_VOCAB_PROMPT) ++ ": a request's {d} prompt ids outside the file join the drafts' vocabulary ({d} ids)\n", .{ e, k });
}
var draft_prompt_logged = std.atomic.Value(bool).init(false);
var draft_whole_logged = std.atomic.Value(bool).init(false);

/// `st`'s draft vocabulary mode for a new request, without its prompt ids: a sampled request drafts every id
/// (`State.draft_whole`), a greedy one the file's ids; what the state held for an earlier request (its prompt ids, a
/// draft queued from them) is dropped. A group round's batched draft reads no more (`dsparkDraftBatched`), so it needs
/// no prompt-id gather; `draftPromptVocab` makes them where a solo round drafts.
pub fn draftVocabMode(m: *Dsv41Model, st: *State, greedy: bool) void {
    if (st.draft_extra) |*x| {
        x.deinit();
        st.draft_extra = null;
    }
    if (m.ds_next) |*a| if (a.st == st) m.dropNext();
    st.draft_whole = !greedy;
}

/// The fused Markov chain's kernels for a request's draft vocabulary sizes (the file's ids and its first
/// `draft_prompt_warm` buckets of prompt ids), built at load so no request's first draft compiles them.
pub fn warmDraftVocab(m: *Dsv41Model, sampled: bool) !void {
    const ds = &(m.dspark orelse return);
    const dv = &(ds.draft orelse return);
    if (dv.k == 0 or !draftPromptWanted()) return;
    for (1..draft_prompt_warm + 1) |b| {
        const k = @min(m.vocab, dv.k + b * draft_prompt_bucket);
        var mh = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(mh);
        try mlx.check(mlx.mlx_zeros(&mh, &[_]c_int{ ci(k), ci(dim(dv.markov_head, 1)) }, 2, mlx.mlx_array_dtype(dv.markov_head), m.s));
        try markov.warm(m.s, dv.markov_embed, mh, ds.conf, m.act, m.ds_block, m.cfg.hidden_size, true, sampled);
    }
}

/// The draft head's f32 logits over a draft's vocabulary (`draftSetOf`) from the normed rows `x`: the file's ids
/// through `ds.headFor`, a request's prompt ids after them through their rows of the trunk's head.
fn draftLogits(sc: *Scope, m: *const Dsv41Model, ds: *const DsparkW, st: ?*const State, x: A) !A {
    // A sampled request's state drafts every id through the trunk's head.
    if (st) |s| if (s.draft_whole) if (ds.draft) |*d| if (d.k > 0) return sc.astype(try m.head.apply(sc, x), .float32);
    const lg = try sc.astype(try ds.headFor(m).apply(sc, x), .float32);
    const s = st orelse return lg;
    const ex = if (s.draft_extra) |*e| e else return lg;
    if (draftSetOf(ds, st) == null) return lg;
    return sc.concat(&.{ lg, try sc.astype(try ex.head.apply(sc, x), .float32) }, -1);
}

/// The bytes a load's draft-only head adds (`MLX_SERVE_DSV41_DRAFT_VOCAB` with a request's prompt ids at
/// `draft_prompt_max`), for the bill; 0 without DSpark stages.
pub fn draftHeadBytes(cfg: *const Config, dspark: bool, pack_dir: ?[]const u8) u64 {
    if (!dspark) return 0;
    const V: u64 = cfg.vocab_size;
    const d: u64 = cfg.hidden_size;
    const r: u64 = cfg.dsv4_dspark_markov_rank;
    const row8: u64 = d + d / 64 * 4;
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = draftVocabPath(&buf, pack_dir) orelse return 0;
    const k: u64 = draftVocabCount(path) orelse return 0;
    var bytes: u64 = k * row8 + V * r * 2 + k * r * 2 + V * 4 + k * 4;
    if (draftPromptWanted()) {
        const e: u64 = @min(draft_prompt_max, V -| k);
        bytes += e * row8 + V * r * 2 + (k + e) * (r * 2 + 4) + V * 4;
    }
    return bytes;
}

/// A pack's own draft vocabulary, read where MLX_SERVE_DSV41_DRAFT_VOCAB is unset.
pub const draft_vocab_file = "draft-vocab.txt";

/// The draft vocabulary file a load reads: MLX_SERVE_DSV41_DRAFT_VOCAB's path (empty or 0: none), else the pack's
/// `draft_vocab_file` where it has one; null: the drafts score every id.
pub fn draftVocabPath(buf: []u8, pack_dir: ?[]const u8) ?[]const u8 {
    if (lev.span(.DRAFT_VOCAB)) |v| return if (v.len == 0 or std.mem.eql(u8, v, "0")) null else v;
    const dir = pack_dir orelse return null;
    const path = std.fmt.bufPrint(buf, "{s}/" ++ draft_vocab_file, .{dir}) catch return null;
    const io = std.Io.Threaded.global_single_threaded.io();
    std.Io.Dir.cwd().access(io, path, .{}) catch return null;
    return path;
}

/// How many ids a draft vocabulary file holds, or null where it does not read.
fn draftVocabCount(path: []const u8) ?u64 {
    const gpa = std.heap.page_allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const text = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 << 20)) catch return null;
    defer gpa.free(text);
    var n: u64 = 0;
    var it = std.mem.tokenizeAny(u8, text, " \t\r\n,");
    while (it.next()) |_| n += 1;
    return n;
}

/// The drafts' own head and tables (`DsparkW.draft`): with a vocabulary file (`MLX_SERVE_DSV41_DRAFT_VOCAB`) the rows
/// of its ids of the trunk's head and of the Markov tables. Null: the drafts read the trunk's head.
fn draftHeadFor(m: *Dsv41Model, vocab_path: ?[]const u8) !?DraftHead {
    const path = vocab_path orelse return null;
    const V = m.vocab;
    const io = std.Io.Threaded.global_single_threaded.io();
    const text = std.Io.Dir.cwd().readFileAlloc(io, path, m.gpa, .limited(64 << 20)) catch |e| {
        log.err("deepseek_v41: MLX_SERVE_DSV41_DRAFT_VOCAB {s}: {s}\n", .{ path, @errorName(e) });
        return e;
    };
    defer m.gpa.free(text);
    var ids_list: std.ArrayList(i32) = .fromOwnedSlice(try parseDraftVocab(m.gpa, text, V));
    defer ids_list.deinit(m.gpa);
    // A multiple of 4 ids (the lowest outside the file), the sizes the fused Markov chain takes.
    if (ids_list.items.len % 4 != 0 and ids_list.items.len < V) {
        const taken = try m.gpa.alloc(bool, V);
        defer m.gpa.free(taken);
        @memset(taken, false);
        for (ids_list.items) |v| taken[@intCast(v)] = true;
        try padIds(m.gpa, &ids_list, taken, 4);
        std.mem.sort(i32, ids_list.items, {}, std.sort.asc(i32));
    }
    const ids = ids_list.items;
    const base = m.head;
    // A sharded draft's ranks score their rows of the whole vocabulary and hold only those rows of the Markov head.
    const why: ?[]const u8 = if (ids.len == 0 or ids.len >= V) "no ids, or every id" else if (m.draft_shard) "a sharded draft (tensor parallel) scores the whole vocabulary" else if (base.ext != null or base.w.ctx == null) "the head is an outside quant plugin's" else null;
    if (why) |r| {
        log.warn("deepseek_v41: MLX_SERVE_DSV41_DRAFT_VOCAB {s} declined ({s}): the drafts score the whole vocabulary\n", .{ path, r });
        return null;
    }
    const ds = &m.dspark.?;
    const k = ids.len;
    const to_draft = try m.gpa.alloc(i32, V);
    defer m.gpa.free(to_draft);
    const perm = try m.gpa.alloc(i32, V);
    defer m.gpa.free(perm);
    draftOrder(ids, to_draft, perm);
    var sc = Scope.init(m.gpa, m.s);
    defer sc.deinit();
    const idx = try sc.ints(ids, &.{ci(k)});
    var d: DraftHead = .{ .head = .{ .w = none, .qp = base.qp }, .k = k };
    d.ids = try m.own(sc.out(idx));
    d.to_draft = try m.own(sc.out(try sc.ints(to_draft, &.{ci(V)})));
    d.markov_embed = try m.own(sc.out(try rowMajor(&sc, try sc.take(ds.markov_embed, try sc.ints(perm, &.{ci(V)}), 0))));
    d.markov_head = try m.own(sc.out(try rowMajor(&sc, try sc.take(ds.markov_head, idx, 0))));
    d.head.w = try m.own(sc.out(try rowMajor(&sc, try sc.take(base.w, idx, 0))));
    if (base.s.ctx != null) d.head.s = try m.own(sc.out(try rowMajor(&sc, try sc.take(base.s, idx, 0))));
    if (base.b.ctx != null) d.head.b = try m.own(sc.out(try rowMajor(&sc, try sc.take(base.b, idx, 0))));
    var ev = [_]A{ d.ids, d.to_draft, d.markov_embed, d.markov_head, d.head.w, d.head.s, d.head.b };
    var n_ev: usize = 0;
    for (ev) |x| if (x.ctx != null) {
        ev[n_ev] = x;
        n_ev += 1;
    };
    try evalAll(ev[0..n_ev]);
    var bytes: usize = 0;
    for ([_]A{ d.head.w, d.head.s, d.head.b }) |x| if (x.ctx != null) {
        bytes += mlx.mlx_array_size(x) * mlx.mlx_array_itemsize(x);
    };
    log.info("deepseek_v41: DSpark draft vocabulary {d} of {d} ids ({s}): the drafts' head reads {d:.1} MB ({s}), their Markov chain {d} rows; the trunk and the verify keep the whole vocabulary\n", .{ k, V, path, @as(f64, @floatFromInt(bytes)) / 1e6, if (base.s.ctx != null) "the trunk's quantized rows" else "dense", k });
    return d;
}

fn bankOf(l: Lin) Bank {
    return .{ .w = l.w, .s = l.s, .b = l.b, .qp = l.qp };
}

/// A constant array of `shape` filled with `v`, owned by `m` and evaluated.
fn ownConst(m: *Dsv41Model, shape: []const c_int, dt: mlx.mlx_dtype, v: f32) !A {
    const one = mlx.mlx_array_new_float(v);
    defer _ = mlx.mlx_array_free(one);
    var o = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_full(&o, shape.ptr, shape.len, one, dt, m.s));
    _ = try m.own(o);
    try mlx.check(mlx.mlx_array_eval(o));
    return o;
}

/// `x` cast to `dt` and evaluated, owned by the model.
fn ownCast(m: *Dsv41Model, x: A, dt: mlx.mlx_dtype) !A {
    var o = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&o, x, dt, m.s));
    _ = try m.own(o);
    try mlx.check(mlx.mlx_array_eval(o));
    return o;
}

/// A weight the forward reads dense, owned by the model: as stored (cast to `dt` when given), or dequantized here
/// when the pack quantized it (to `dt`, else the activation dtype).
fn ownDense(m: *Dsv41Model, w: *const Weights, in_dim: usize, comptime base: []const u8, args: anytype, dt: ?mlx.mlx_dtype) !A {
    const l = try getLin(m, w, in_dim, base, args);
    if (l.ext != null or l.qp.mode == .gguf) return error.Dsv41QuantGeometry;
    if (l.s.ctx == null) return if (dt) |d| ownCast(m, l.w, d) else l.w;
    var o = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_dequantize(&o, l.w, l.s, l.b, mlx.mlx_optional_int.some(@intCast(l.qp.group_size)), mlx.mlx_optional_int.some(@intCast(l.qp.bits)), l.qp.mode.cstr(), none, .{ .value = dt orelse m.act, .has_value = true }, m.s));
    _ = try m.own(o);
    try mlx.check(mlx.mlx_array_eval(o));
    return o;
}

fn ownReshape(m: *Dsv41Model, x: A, shape: []const c_int) !A {
    var o = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_reshape(&o, x, shape.ptr, shape.len, m.s));
    _ = try m.own(o);
    try mlx.check(mlx.mlx_array_eval(o));
    return o;
}

fn loadHc(m: *Dsv41Model, w: *const Weights, comptime pfx: []const u8, li: usize, comptime which: []const u8) !Hc {
    const hc = m.cfg.dsv4_hc_mult;
    const scale = try ownCast(m, try getW(w, pfx ++ ".{d}.hc_" ++ which ++ "_scale", .{li}), .float32);
    var ids: [64]i32 = undefined;
    const mix = (2 + hc) * hc;
    for (0..mix) |k| ids[k] = if (k < hc) 0 else if (k < 2 * hc) 1 else 2;
    const idx = mlx.mlx_array_new_data(&ids, &[_]c_int{ci(mix)}, 1, .int32);
    defer _ = mlx.mlx_array_free(idx);
    var sv = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_take_axis(&sv, scale, idx, 0, m.s));
    _ = try m.own(sv);
    try mlx.check(mlx.mlx_array_eval(sv));
    return .{
        .fn_w = try ownCast(m, try getW(w, pfx ++ ".{d}.hc_" ++ which ++ "_fn", .{li}), .float32),
        .scale = sv,
        .base = try ownCast(m, try getW(w, pfx ++ ".{d}.hc_" ++ which ++ "_base", .{li}), .float32),
    };
}

/// Routed experts: stacked banks under the pack's names, or per-expert
/// tensors stacked here.
/// `a` and `b` (same quantized format) as one array of their rows stacked
/// along `axis`; the originals released (owned, or the weights map's).
fn fuseRows(m: *Dsv41Model, w: *Weights, a: Lin, b: Lin, axis: c_int) !?Lin {
    if (a.s.ctx == null or b.s.ctx == null or a.qp.mode == .gguf or a.qp.bits != b.qp.bits or a.qp.group_size != b.qp.group_size or a.qp.mode != b.qp.mode or (a.b.ctx == null) != (b.b.ctx == null)) return null;
    var out: Lin = .{ .w = none, .qp = a.qp };
    inline for (.{ "w", "s", "b" }) |f| {
        const x = @field(a, f);
        if (x.ctx != null) {
            const vec = mlx.mlx_vector_array_new_data(&[_]A{ x, @field(b, f) }, 2);
            defer _ = mlx.mlx_vector_array_free(vec);
            var o = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_concatenate_axis(&o, vec, axis, m.s));
            @field(out, f) = try m.own(o);
            try mlx.check(mlx.mlx_array_eval(o));
        }
    }
    inline for (.{ "w", "s", "b" }) |f| {
        release(m, w, @field(a, f));
        release(m, w, @field(b, f));
    }
    return out;
}

/// A KV source's compressor: above ratio 1 its kv and gate rows as one linear (`poolLin`), an outside plugin's apart.
fn compOf(m: *Dsv41Model, w: *Weights, comptime pfx: []const u8, li: usize, ratio: u8) !Comp {
    const d = m.cfg.hidden_size;
    const kv = try getLin(m, w, d, pfx ++ ".{d}.attn.compressor.wkv", .{li});
    const norm = try ownCast(m, try getW(w, pfx ++ ".{d}.attn.compressor.norm.weight", .{li}), m.act);
    if (ratio <= 1) return .{ .wkv = kv, .norm = norm };
    const gate = try getLin(m, w, d, pfx ++ ".{d}.attn.compressor.wgate", .{li});
    if (kv.ext != null or gate.ext != null) return .{ .wkv = kv, .wgate = gate, .norm = norm };
    return .{ .wkv = try poolLin(m, w, kv, gate), .norm = norm };
}
/// `kv` and `gate` as `Comp.wkv` holds them above ratio 1: rows fused when the
/// formats agree (affine scales and biases widened to f32; dense rows as
/// stored, `denseF32x` reads them), else both dequantized to f32 rows.
fn poolLin(m: *Dsv41Model, w: *Weights, kv: Lin, gate: Lin) !Lin {
    if (try fuseRows(m, w, kv, gate, 0)) |f| {
        var out = f;
        if (f.qp.mode == .affine) inline for (.{ "s", "b" }) |n| if (@field(f, n).ctx != null) {
            @field(out, n) = try m.own(try evalOne(try astypeArr(@field(f, n), .float32, m.s)));
            release(m, w, @field(f, n));
        };
        return out;
    }
    const dense = kv.s.ctx == null and gate.s.ctx == null and mlx.mlx_array_dtype(kv.w) == mlx.mlx_array_dtype(gate.w);
    var rows: [2]A = undefined;
    for ([_]Lin{ kv, gate }, &rows) |l, *r| {
        var d = mlx.mlx_array_new();
        if (dense) try mlx.check(mlx.mlx_copy(&d, l.w, m.s)) else if (l.s.ctx == null) try mlx.check(mlx.mlx_astype(&d, l.w, .float32, m.s)) else try mlx.check(mlx.mlx_dequantize(&d, l.w, l.s, l.b, mlx.mlx_optional_int.some(@intCast(l.qp.group_size)), mlx.mlx_optional_int.some(@intCast(l.qp.bits)), l.qp.mode.cstr(), none, .{ .value = .float32, .has_value = true }, m.s));
        r.* = d;
    }
    defer for (rows) |r| {
        _ = mlx.mlx_array_free(r);
    };
    const vec = mlx.mlx_vector_array_new_data(&rows, 2);
    defer _ = mlx.mlx_vector_array_free(vec);
    var o = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_concatenate_axis(&o, vec, 0, m.s));
    const out: Lin = .{ .w = try m.own(try evalOne(o)) };
    inline for (.{ "w", "s", "b" }) |n| {
        release(m, w, @field(kv, n));
        release(m, w, @field(gate, n));
    }
    return out;
}

fn astypeArr(x: A, dt: mlx.mlx_dtype, s: S) !A {
    var o = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&o, x, dt, s));
    return o;
}

fn evalOne(x: A) !A {
    mlx.check(mlx.mlx_array_eval(x)) catch |e| {
        _ = mlx.mlx_array_free(x);
        return e;
    };
    return x;
}

/// Free `x` wherever it is held: the model's owned list or the weights map.
fn release(m: *Dsv41Model, w: *Weights, x: A) void {
    if (x.ctx == null) return;
    for (m.owned.items, 0..) |o, i| if (o.ctx == x.ctx) {
        _ = mlx.mlx_array_free(m.owned.swapRemove(i));
        return;
    };
    var it = w.map.iterator();
    while (it.next()) |kv| if (kv.value_ptr.ctx == x.ctx) {
        w.remove(kv.key_ptr.*);
        return;
    };
}

fn fuseExperts(m: *Dsv41Model, w: *Weights, e: Experts) !Experts {
    const g: Lin = .{ .w = e.gate.w, .s = e.gate.s, .b = e.gate.b, .qp = e.gate.qp };
    const u: Lin = .{ .w = e.up.w, .s = e.up.s, .b = e.up.b, .qp = e.up.qp };
    const f = (try fuseRows(m, w, g, u, 1)) orelse return e;
    const gu = bankOf(f);
    return .{ .gate = .{ .w = none }, .up = .{ .w = none }, .down = e.down, .gu = gu, .views = .{ try oneExpert(m, gu), try oneExpert(m, e.down) }, .scale = e.scale };
}

fn oneExpert(m: *Dsv41Model, b: Bank) !Bank {
    var out = b;
    inline for (.{ "w", "s", "b" }) |f| if (@field(b, f).ctx != null) {
        const a = @field(b, f);
        var v = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_slice(&v, a, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, ci(dim(a, 1)), ci(dim(a, 2)) }, 3, &[_]c_int{ 1, 1, 1 }, 3, m.s));
        @field(out, f) = try m.own(v);
    };
    return out;
}

fn loadExperts(m: *Dsv41Model, w: *Weights, comptime pfx: []const u8, li: usize, n_experts: usize, inter: usize) !Experts {
    var e = try loadBanks(m, w, pfx, li, n_experts, inter);
    e.scale = try expertScales(m, w, pfx, li, &e);
    if (e.scale[0] != null and mx_view.on()) try mxView(m, w, pfx, li, &e);
    return e;
}

/// `MLX_SERVE_DSV41_MXFP4_VIEW`: the NVFP4 bank served as the MXFP4 bank of its values (`mx_view.scales`), its e4m3
/// scales and globals let go a layer at a time, so the two scale sets never sit whole side by side; else NVFP4, named.
fn mxView(m: *Dsv41Model, w: *Weights, comptime pfx: []const u8, li: usize, e: *Experts) !void {
    const t0 = crt.monotonicMs();
    const banks = [3]*Bank{ &e.gate, &e.up, &e.down };
    var mx: [3]A = .{ none, none, none };
    defer for (mx) |x| if (x.ctx != null) {
        _ = mlx.mlx_array_free(x);
    };
    for (banks, e.scale, &mx, 0..) |b, g, *x, i| switch (try mx_view.scales(m.gpa, m.s, b.s, g.?)) {
        .mx => |a| x.* = a,
        .nv => |why| {
            var buf: NameBuf = undefined;
            m.view.refused += 1;
            return mx_view.refused(std.fmt.bufPrint(&buf, pfx ++ ".{d}.ffn.experts", .{li}) catch pfx, i, why);
        },
    };
    for (banks, &mx) |b, *x| {
        m.view.nv_bytes += mlx.mlx_array_size(b.s);
        m.view.mx_bytes += mlx.mlx_array_size(x.*);
        release(m, w, b.s);
        const a = x.*;
        x.* = none;
        b.s = try m.own(a);
        b.qp = .{ .bits = 4, .group_size = 32, .mode = .mxfp4 };
    }
    for (e.scale) |g| m.view.nv_bytes += mlx.mlx_array_size(g.?) * mlx.mlx_array_itemsize(g.?);
    inline for (scale_names) |nm| {
        var buf: NameBuf = undefined;
        w.remove(std.fmt.bufPrint(&buf, pfx ++ nm, .{li}) catch return error.NameTooLong);
    }
    e.scale = .{ null, null, null };
    m.view.viewed += 1;
    m.view.ms += crt.monotonicMs() - t0;
}

const scale_names = [3][]const u8{ ".{d}.ffn.experts.gate_proj.expert_scale", ".{d}.ffn.experts.up_proj.expert_scale", ".{d}.ffn.experts.expert_scale" };

/// ModelOpt's per-expert globals of an NVFP4 bank (`scripts/dsv41_nvfp4_pack.py --experts-nvfp4`): gate, up and down,
/// each `[E]` bf16, finite and positive (`modelopt_pack.globalScale`'s rule). All three or none (the swiglu clamp keeps
/// the up scale apart from the down's), on an MLX NVFP4 bank, neither streamed nor tensor-split; refused by name else.
fn expertScales(m: *Dsv41Model, w: *Weights, comptime pfx: []const u8, li: usize, e: *const Experts) ![3]?A {
    var out: [3]?A = .{ null, null, null };
    var n: usize = 0;
    inline for (scale_names, 0..) |nm, i| if (getOpt(w, pfx ++ nm, .{li})) |a| {
        out[i] = a;
        n += 1;
    };
    if (n == 0) return out;
    var buf: NameBuf = undefined;
    const name = std.fmt.bufPrint(&buf, pfx ++ ".{d}.ffn.experts", .{li}) catch return error.NameTooLong;
    if (n != 3) {
        log.err("deepseek_v41: {s} has {d} of ModelOpt's three per-expert scales (gate_proj, up_proj, down on the route)\n", .{ name, n });
        return error.Dsv41ExpertScales;
    }
    if (e.ext != null or e.gate.qp.mode != .nvfp4 or e.down.qp.mode != .nvfp4) {
        log.err("deepseek_v41: {s} carries per-expert scales beside banks that are not MLX nvfp4\n", .{name});
        return error.Dsv41ExpertScales;
    }
    if (m.tp != null) {
        log.err("deepseek_v41: {s}: per-expert scales under a tensor split are not served\n", .{name});
        return error.Dsv41ExpertScales;
    }
    const experts = dim(e.gate.w, 0);
    for (out, 0..) |a, i| {
        const v = a.?;
        if (mlx.getShape(v).len != 1 or dim(v, 0) != experts or mlx.mlx_array_dtype(v) != .bfloat16) {
            log.err("deepseek_v41: {s}{s} is not [{d}] bf16\n", .{ name, scale_names[i][".{d}.ffn.experts".len..], experts });
            return error.Dsv41ExpertScales;
        }
        var f = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(f);
        try mlx.check(mlx.mlx_astype(&f, v, .float32, m.s));
        try mlx.check(mlx.mlx_array_eval(f));
        const host = (mlx.mlx_array_data_float32(f) orelse return error.NoData)[0..experts];
        for (host, 0..) |x, ex| if (!std.math.isFinite(x) or x <= 0) {
            log.err("deepseek_v41: {s}{s}[{d}] = {d}: a global scale must be finite and positive\n", .{ name, scale_names[i][".{d}.ffn.experts".len..], ex, x });
            return error.Dsv41ExpertScales;
        };
    }
    return out;
}

fn loadBanks(m: *Dsv41Model, w: *Weights, comptime pfx: []const u8, li: usize, n_experts: usize, inter: usize) !Experts {
    const d = m.cfg.hidden_size;
    if (getOpt(w, pfx ++ ".{d}.ffn.experts.gate_proj.weight", .{li}) != null) return .{
        .gate = bankOf(try getLin(m, w, d, pfx ++ ".{d}.ffn.experts.gate_proj", .{li})),
        .up = bankOf(try getLin(m, w, d, pfx ++ ".{d}.ffn.experts.up_proj", .{li})),
        .down = bankOf(try getLin(m, w, inter, pfx ++ ".{d}.ffn.experts.down_proj", .{li})),
    };
    if (getOpt(w, pfx ++ ".{d}.ffn.experts.w1.weight", .{li}) != null) return .{
        .gate = bankOf(try getLin(m, w, d, pfx ++ ".{d}.ffn.experts.w1", .{li})),
        .up = bankOf(try getLin(m, w, d, pfx ++ ".{d}.ffn.experts.w3", .{li})),
        .down = bankOf(try getLin(m, w, inter, pfx ++ ".{d}.ffn.experts.w2", .{li})),
    };
    if (try outsideBank(m, pfx ++ ".{d}.ffn.experts.w1", li, d)) |g| {
        const u = (try outsideBank(m, pfx ++ ".{d}.ffn.experts.w3", li, d)) orelse return error.MissingWeight;
        const dn = (try outsideBank(m, pfx ++ ".{d}.ffn.experts.w2", li, inter)) orelse return error.MissingWeight;
        // The banks hold the experts now: the map's copies go, or they are resident twice.
        var buf: NameBuf = undefined;
        w.dropPrefix(std.fmt.bufPrint(&buf, pfx ++ ".{d}.ffn.experts.", .{li}) catch return error.NameTooLong);
        return .{ .gate = .{ .w = none }, .up = .{ .w = none }, .down = .{ .w = none }, .ext = .{ g, u, dn } };
    }
    if (getOpt(w, pfx ++ ".{d}.ffn.experts.0.w1.weight", .{li}) != null) {
        var banks: [3]Bank = undefined;
        inline for (.{ "w1", "w3", "w2" }, 0..) |proj, k| {
            const in_dim = if (k == 2) inter else d;
            var parts: [3]std.ArrayList(A) = .{ .empty, .empty, .empty };
            defer for (&parts) |*p| p.deinit(m.gpa);
            var first: Lin = undefined;
            for (0..n_experts) |e| {
                const l = try getLin(m, w, in_dim, pfx ++ ".{d}.ffn.experts.{d}." ++ proj, .{ li, e });
                if (e == 0) first = l;
                if (l.qp.bits != first.qp.bits or l.qp.group_size != first.qp.group_size or l.qp.mode != first.qp.mode or (l.b.ctx == null) != (first.b.ctx == null)) return error.Dsv41QuantGeometry;
                try parts[0].append(m.gpa, l.w);
                if (l.s.ctx != null) try parts[1].append(m.gpa, l.s);
                if (l.b.ctx != null) try parts[2].append(m.gpa, l.b);
            }
            var bank: Bank = .{ .w = undefined, .qp = first.qp };
            inline for (.{ .{ "w", "weight" }, .{ "s", "scales" }, .{ "b", "biases" } }, 0..) |f, p| {
                if (parts[p].items.len > 0) {
                    @field(bank, f[0]) = try m.own(try mlx.stackEvaluated(parts[p].items, m.s));
                    // The stack holds the experts now: the map's copies go, or the bank is resident twice.
                    for (0..n_experts) |e| {
                        var buf: NameBuf = undefined;
                        w.remove(std.fmt.bufPrint(&buf, pfx ++ ".{d}.ffn.experts.{d}." ++ proj ++ "." ++ f[1], .{ li, e }) catch return error.NameTooLong);
                    }
                }
            }
            banks[k] = bank;
        }
        return .{ .gate = banks[0], .up = banks[1], .down = banks[2] };
    }
    log.err("deepseek_v41: {s}.{d} has no routed experts\n", .{ pfx, li });
    return error.MissingWeight;
}

/// A streamed layer's experts: none resident. A slot row is not an expert id, so per-expert scales are refused by name.
fn streamedExperts(w: *Weights, comptime pfx: []const u8, li: usize) !Experts {
    if (getOpt(w, pfx ++ scale_names[0], .{li}) != null) {
        log.err("deepseek_v41: layer {d}'s per-expert scales: streamed experts are not served with them\n", .{li});
        return error.Dsv41StreamedExpertScales;
    }
    return .{ .gate = .{ .w = none }, .up = .{ .w = none }, .down = .{ .w = none } };
}

pub fn loadLayer(m: *Dsv41Model, w: *Weights, comptime pfx: []const u8, li: usize, trunk_li: ?usize) !Layer {
    const c = &m.cfg;
    const d = c.hidden_size;
    // A tensor split slices the trunk's heads and experts; the DSpark stages load whole unless they split too.
    const whole: usize = if (trunk_li == null and !m.draft_shard) if (m.tp) |t| t.size else 1 else 1;
    const heads = c.num_attention_heads * whole;
    const hd = c.head_dim;
    const og = c.dsv4_o_groups * whole;
    const inter = c.moe_intermediate_size * whole;
    const ol = c.dsv4_o_lora_rank;
    const ratio: u8 = if (trunk_li) |t| c.dsv4_compress_ratios[t] else 0;
    const is_kv = if (trunk_li) |t| m.isKvSource(t) else false;
    const is_ix = if (trunk_li) |t| m.isIndexSource(t) else false;
    var wo_a = try getLin(m, w, heads * hd / og, pfx ++ ".{d}.attn.wo_a", .{li});
    // The plugin stacked an outside `wo_a`'s slices: the map's copies go, or they are resident twice.
    if (wo_a.ext != null) {
        var buf: NameBuf = undefined;
        w.dropPrefix(std.fmt.bufPrint(&buf, pfx ++ ".{d}.attn.wo_a.", .{li}) catch return error.NameTooLong);
    }
    if (wo_a.ext == null and wo_a.s.ctx == null) if (try exactMxfp8(m.s, wo_a.w)) |pair| {
        // A decode step reads every wo_a: half the bytes, the same values.
        wo_a = .{ .w = try m.own(pair[0]), .s = try m.own(pair[1]), .qp = .{ .bits = 8, .group_size = 32, .mode = .mxfp8 } };
        var buf: NameBuf = undefined;
        w.remove(try std.fmt.bufPrint(&buf, pfx ++ ".{d}.attn.wo_a.weight", .{li}));
    };
    inline for (.{ "w", "s", "b" }) |field| {
        const x = @field(wo_a, field);
        if (x.ctx != null) @field(wo_a, field) = try ownReshape(m, x, &.{ ci(og), ci(ol), @intCast(dim(x, -1)) });
    }
    const sink = blk: {
        const raw = try getW(w, pfx ++ ".{d}.attn.attn_sink", .{li});
        var r = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&r, raw, &[_]c_int{ 1, ci(heads), 1 }, 3, m.s));
        defer _ = mlx.mlx_array_free(r);
        break :blk try ownCast(m, r, .float32);
    };
    const n_experts: usize = if (trunk_li == null) c.dsv41_dspark_experts else c.num_experts;
    var ly: Layer = .{
        .attn_norm = try ownCast(m, try getW(w, pfx ++ ".{d}.attn_norm.weight", .{li}), m.act),
        .ffn_norm = try ownCast(m, try getW(w, pfx ++ ".{d}.ffn_norm.weight", .{li}), m.act),
        .q_norm = try ownCast(m, try getW(w, pfx ++ ".{d}.attn.q_norm.weight", .{li}), m.act),
        .kv_norm = try ownCast(m, try getW(w, pfx ++ ".{d}.attn.kv_norm.weight", .{li}), m.act),
        .hc_attn = try loadHc(m, w, pfx, li, "attn"),
        .hc_ffn = try loadHc(m, w, pfx, li, "ffn"),
        .wq_a = try getLin(m, w, d, pfx ++ ".{d}.attn.wq_a", .{li}),
        .wq_b = try getLin(m, w, c.dsv4_q_lora_rank, pfx ++ ".{d}.attn.wq_b", .{li}),
        .wkv = try getLin(m, w, d, pfx ++ ".{d}.attn.wkv", .{li}),
        .wo_a = wo_a,
        .wo_b = try getLin(m, w, og * ol, pfx ++ ".{d}.attn.wo_b", .{li}),
        .sink = sink,
        .ratio = ratio,
        .comp = if (is_kv) try compOf(m, w, pfx, li, ratio) else null,
        .idx = if (is_ix) .{
            .wq_b = try getLin(m, w, c.dsv4_q_lora_rank, pfx ++ ".{d}.attn.indexer.wq_b", .{li}),
            .weights_proj = try actLin(m, w, try getLin(m, w, d, pfx ++ ".{d}.attn.indexer.weights_proj", .{li})),
            .wk = if (is_kv) try actLin(m, w, try getLin(m, w, hd, pfx ++ ".{d}.attn.indexer.wk", .{li})) else null,
            .k_norm = if (is_kv) try ownCast(m, try getW(w, pfx ++ ".{d}.attn.indexer.k_norm.weight", .{li}), m.act) else none,
        } else null,
        .gate_w = try getW(w, pfx ++ ".{d}.ffn.gate.weight", .{li}),
        .gate_bias = try ownReshape(m, try ownCast(m, try getW(w, pfx ++ ".{d}.ffn.gate.bias", .{li}), .float32), &.{ 1, ci(n_experts) }),
        .top_k = if (trunk_li == null) c.dsv41_dspark_top_k else c.num_experts_per_tok,
        .shared = .{
            try getLin(m, w, d, pfx ++ ".{d}.ffn.shared_experts.w1", .{li}),
            try getLin(m, w, d, pfx ++ ".{d}.ffn.shared_experts.w3", .{li}),
            try getLin(m, w, inter, pfx ++ ".{d}.ffn.shared_experts.w2", .{li}),
        },
        .experts = if (trunk_li != null and m.streamed_experts) try streamedExperts(w, pfx, li) else try fuseExperts(m, w, try loadExperts(m, w, pfx, li, n_experts, inter)),
    };
    if (trunk_li == 0) for ([_]Bank{ ly.experts.gate, ly.experts.down }) |bank| if (gguf_kernels.infoOf(bank.w, bank.s)) |gi| if (gi.ty == .q3_k) {
        log.warn("[dsv41] Q3_K expert banks decode on the composed path, not the fused GGUF FFN (docs/known-issues.md)\n", .{});
        break;
    };
    if (trunk_li != null) if (getOpt(w, pfx ++ ".{d}.ffn.gate.bias_vl", .{li})) |b| {
        ly.gate_bias_vl = try ownReshape(m, try ownCast(m, b, .float32), &.{ 1, ci(n_experts) });
    };
    if (try fuseRows(m, w, ly.shared[0], ly.shared[1], 0)) |f| {
        ly.shared_gu = f;
        ly.shared[0] = .{ .w = none };
        ly.shared[1] = .{ .w = none };
    }
    // DSpark's stages also project a window row alone (`kvRow`).
    if (trunk_li != null) if (try fuseRows(m, w, ly.wq_a, ly.wkv, 0)) |f| {
        ly.q_kv = f;
        ly.wq_a = .{ .w = none };
        ly.wkv = .{ .w = none };
    };
    // `MLX_SERVE_DSV41_DRAFT_QKV` (read at load): a stage's rows fused too, the q_kv `dkern.in_proj` reads (without it
    // in_proj declines every stage, so `stageFused` never runs and DRAFT_FUSED fuses only the stage's FFN half), its wkv
    // then a view of the fused rows for `kvRow`'s window rows: the same weights, no second copy.
    if (trunk_li == null and lev.onUnlessZero(.DRAFT_QKV) and ly.wq_a.s.ctx != null and ly.wkv.s.ctx != null) {
        const qa_rows = dim(ly.wq_a.w, 0);
        const kv_rows = dim(ly.wkv.w, 0);
        if (try fuseRows(m, w, ly.wq_a, ly.wkv, 0)) |f| {
            ly.q_kv = f;
            ly.wq_a = .{ .w = none };
            ly.wkv = try rowView(m, f, qa_rows, qa_rows + kv_rows);
            if (!draft_qkv_logged.swap(true, .monotonic)) log.info(lev.line(.DRAFT_QKV) ++ ": a DSpark stage's wq_a and wkv rows fused into q_kv at load\n", .{});
        }
    }
    return ly;
}
var draft_qkv_logged = std.atomic.Value(bool).init(false);

/// Rows [lo, hi) of the quantized linear `l` as views of its arrays (no copy).
pub fn rowView(m: *Dsv41Model, l: Lin, lo: usize, hi: usize) !Lin {
    var out: Lin = .{ .w = none, .qp = l.qp };
    inline for (.{ "w", "s", "b" }) |f| {
        const x = @field(l, f);
        if (x.ctx != null) {
            const sh = mlx.getShape(x);
            var start: [4]c_int = @splat(0);
            var stop: [4]c_int = undefined;
            const strides: [4]c_int = @splat(1);
            @memcpy(stop[0..sh.len], sh);
            start[0] = ci(lo);
            stop[0] = ci(hi);
            var o = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(&o, x, &start, sh.len, &stop, sh.len, &strides, sh.len, m.s));
            @field(out, f) = try m.own(o);
            try mlx.check(mlx.mlx_array_eval(o));
        }
    }
    return out;
}

/// `inference/model.py` `precompute_freqs_cis` as fast_rope periods: YaRN
/// fades the dims past the training context by `factor` when `orig > 0`.
fn buildRope(m: *Dsv41Model, base: f64, orig: u32, factor: f64, beta_fast: f64, beta_slow: f64) !Rope {
    const rd = m.cfg.dsv4_rope_head_dim;
    var fwd: [256]f32 = undefined;
    var inv: [256]f32 = undefined;
    const dimf: f64 = @floatFromInt(rd);
    var low: f64 = 0;
    var high: f64 = 0;
    if (orig > 0) {
        const corr = struct {
            fn f(rot: f64, dd: f64, b: f64, o: f64) f64 {
                return dd * @log(o / (rot * 2.0 * std.math.pi)) / (2.0 * @log(b));
            }
        }.f;
        const o: f64 = @floatFromInt(orig);
        low = @max(@floor(corr(beta_fast, dimf, base, o)), 0);
        high = @min(@ceil(corr(beta_slow, dimf, base, o)), dimf - 1);
    }
    for (0..rd / 2) |k| {
        const e: f32 = @as(f32, @floatFromInt(2 * k)) / @as(f32, @floatFromInt(rd));
        var fr: f32 = 1.0 / std.math.pow(f32, @floatCast(base), e);
        if (orig > 0) {
            const ramp: f32 = @floatCast(std.math.clamp((@as(f64, @floatFromInt(k)) - low) / @max(high - low, 1e-3), 0, 1));
            const smooth = 1 - ramp;
            fr = fr / @as(f32, @floatCast(factor)) * (1 - smooth) + fr * smooth;
        }
        fwd[k] = 1.0 / fr;
        inv[k] = -fwd[k];
    }
    const shape = [_]c_int{ci(rd / 2)};
    return .{
        .fwd = try m.own(mlx.mlx_array_new_data(&fwd, &shape, 1, .float32)),
        .inv = try m.own(mlx.mlx_array_new_data(&inv, &shape, 1, .float32)),
    };
}

/// Decode attention for one (row, head) per threadgroup: the window rows the
/// query sees (read from the ring after this step's write) then its selected
/// compressed rows, f32 online softmax split over NSG simdgroups, the sink in
/// the denominator only. meta = {p0, L, K, window, cap, n_comp}.
const ATTN_DEC_BODY = kernelSource("plugins/deepseek_v41/kernels/attn_dec_body.metal");
pub const ATTN_DEC_SOURCE = ATTN_DEC_BODY ++ kernelSource("plugins/deepseek_v41/kernels/attn_dec_epilogue.metal");

/// `ropeTail` with `attnOut`'s inverse periods on a head channel the attention
/// just wrote (`v`, at position `pos`): pairs are adjacent lanes, so every lane
/// of the simdgroup must call it. `P`: MLX passes `periods` as a constant
/// pointer under 8 elements, else a device one.
pub const UNROPE_HEADER = kernelSource("plugins/deepseek_v41/kernels/unrope_header.metal");

/// `ATTN_DEC_SOURCE` over one of S splits of its rows: the split's max, sum and
/// unnormalized output (`ATTN_MERGE_SOURCE` finishes it).
pub const ATTN_SPLIT_SOURCE = ATTN_DEC_BODY ++ kernelSource("plugins/deepseek_v41/kernels/attn_split_epilogue.metal");

/// The S partials of one (row, head) `ATTN_SPLIT_SOURCE` wrote, merged with
/// the sink in the denominator, then `attnOut`'s inverse rope (as
/// `ATTN_DEC_SOURCE` ends); one thread a channel.
pub const ATTN_MERGE_SOURCE = kernelSource("plugins/deepseek_v41/kernels/attn_merge.metal");

/// Swept on M5 Ultra over 4..8 simdgroups and 1..4 rows a pass: 8 x 1.
pub const ATTN_DEC_NSG = 8;

/// A wide span's softmax, one simdgroup per (row, head): the raw window scores
/// `lw` [L*H, Wk] under the band (query l sees columns (wp + l - window, wp + l]),
/// the raw selected scores `lc` [L, H, K] where the pick is >= 0, scaled by
/// `scal` here in f32, max and sum in f32 with the sink in the denominator
/// only, the normalized probabilities written in `OT`. NJ columns a lane.
/// meta = {wp, window, Wk, K}.
pub const ATTN_SOFTMAX_SOURCE = kernelSource("plugins/deepseek_v41/kernels/attn_softmax.metal");

/// The most window + selected columns `attnWide` scores (NJ <= 32 floats a lane); wider spans keep the f32 chain.
const ATTN_SOFTMAX_MAX_COLS = 1024;

/// `attnGather`'s three kernels: scores of each row against its own window and selected rows read in place
/// (`ATTN_QK_SOURCE`), the masked softmax with the sink (`ATTN_SM_SOURCE`), the weighted rows (`ATTN_PV_SOURCE`).
pub const ATTN_QK_SOURCE = kernelSource("plugins/deepseek_v41/kernels/attn_qk.metal");
pub const ATTN_SM_SOURCE = kernelSource("plugins/deepseek_v41/kernels/attn_sm.metal");
pub const ATTN_PV_SOURCE = kernelSource("plugins/deepseek_v41/kernels/attn_pv.metal");
pub const MPP_HEADER = kernelSource("kernels/common/mpp_tensor.metal");

pub const GatherAttn = struct {
    qk: mlx.mlx_fast_metal_kernel,
    sm: mlx.mlx_fast_metal_kernel,
    pv: mlx.mlx_fast_metal_kernel,

    /// The query tail: `qk` over the unroped heads and their roped tail.
    qk_t: mlx.mlx_fast_metal_kernel,
    /// scratch_attn.zig: the launches' ring twins (attn_twins.zig), derived and built at load.
    ring: RingTwins,
    /// MLX_SERVE_DSV41_FLASH_ATTN (flash_attn.zig): the flash kernel (its grouped store) and its heads-region twin
    /// (the run region); null off.
    flash: ?mlx.mlx_fast_metal_kernel = null,
    flash_heads: ?mlx.mlx_fast_metal_kernel = null,
    pub const FLASH_INS = [_][*:0]const u8{ "q", "kw", "comp", "picks", "meta", "qt", "sink", "scal", "periods" };
    pub const RingTwins = struct {
        qk: mlx.mlx_fast_metal_kernel,
        qk_t: mlx.mlx_fast_metal_kernel,
        sm: mlx.mlx_fast_metal_kernel,
        pv: mlx.mlx_fast_metal_kernel,
        /// pv's twin writing a span's grouped heads into its run's region.
        pv_heads: mlx.mlx_fast_metal_kernel,
        /// Each twin's text from the stock one (a missed anchor refuses the load by name), then built. `pv_src`: pv's
        /// text as served (attn_core.zig's DT-64 one).
        fn init(pv_src: []const u8) !RingTwins {
            const a = std.heap.page_allocator;
            const s_io = [_]sat.twins.Io{.{ .name = "s", .mtype = "float" }};
            const p_io = [_]sat.twins.Io{.{ .name = "p", .mtype = "float16_t" }};
            const t_qk = try sat.twins.derive(a, ATTN_QK_SOURCE, MPP_HEADER, &s_io, &.{});
            defer a.free(t_qk);
            const t_qkt = try sat.twins.derive(a, qtail.attn_qk_t_source, MPP_HEADER, &s_io, &.{});
            defer a.free(t_qkt);
            const t_sm = try sat.twins.derive(a, ATTN_SM_SOURCE, "", &p_io, &s_io);
            defer a.free(t_sm);
            const t_pv = try sat.twins.derive(a, pv_src, MPP_HEADER, &.{}, &p_io);
            defer a.free(t_pv);
            const qk = try buildKernel("dsv41_attn_qk_ring", &.{ "q", "kw", "comp", "picks", "meta", "s_dst", "dep", "soff" }, &.{"carrier"}, t_qk.ptr, MPP_HEADER);
            errdefer _ = mlx.mlx_fast_metal_kernel_free(qk);
            const qk_t = try buildKernel("dsv41_attn_qk_t_ring", &.{ "q", "kw", "comp", "picks", "meta", "qt", "s_dst", "dep", "soff" }, &.{"carrier"}, t_qkt.ptr, MPP_HEADER);
            errdefer _ = mlx.mlx_fast_metal_kernel_free(qk_t);
            const sm = try buildKernel("dsv41_attn_sm_ring", &.{ "s_rg", "picks", "sink", "meta", "scal", "p_dst", "dep", "soff" }, &.{"carrier"}, t_sm.ptr, "");
            errdefer _ = mlx.mlx_fast_metal_kernel_free(sm);
            const pv = try buildKernel("dsv41_attn_pv64_ring", &.{ "p_rg", "kw", "comp", "picks", "meta", "periods", "dep", "soff" }, &.{ "o", "carrier" }, t_pv.ptr, MPP_HEADER);
            errdefer _ = mlx.mlx_fast_metal_kernel_free(pv);
            return .{ .qk = qk, .qk_t = qk_t, .sm = sm, .pv = pv, .pv_heads = try headsTwin(pv_src) };
        }
        /// pv's twin with its p from the ring's slot (`soff[0]`) and its grouped heads
        /// stored into its run's region (`o_dst`, `[rows, og, in]`, the span's first row `soff[1]`): the stock grouped
        /// store moved to that layout (the same values; a missed statement refuses the load by name), `dep2` the
        /// region's last reader.
        fn headsTwin(pv_src: []const u8) !mlx.mlx_fast_metal_kernel {
            const a = std.heap.page_allocator;
            const subs = [_]sat.twins.Sub{.{
                .old = "    device OT* dst = o + (size_t(h / hg) * L + l) * size_t(hg * D) + size_t(h % hg) * D + d;\n",
                .new = "    device OT* dst = o + (size_t(soff[1] + l) * G + size_t(h / hg)) * size_t(hg * D) + size_t(h % hg) * D + d;\n",
            }};
            const t = try sat.twins.deriveWith(a, pv_src, MPP_HEADER, &.{.{ .name = "o", .mtype = "OT", .off = null }}, &.{.{ .name = "p", .mtype = "float16_t" }}, &subs, &.{"dep2"});
            defer a.free(t);
            return buildKernel("dsv41_attn_pv64_heads", &.{ "p_rg", "kw", "comp", "picks", "meta", "periods", "dep", "soff", "o_dst", "dep2" }, &.{"carrier"}, t.ptr, MPP_HEADER);
        }
        fn deinit(self: *RingTwins) void {
            _ = mlx.mlx_fast_metal_kernel_free(self.qk);
            _ = mlx.mlx_fast_metal_kernel_free(self.qk_t);
            _ = mlx.mlx_fast_metal_kernel_free(self.sm);
            _ = mlx.mlx_fast_metal_kernel_free(self.pv);
            _ = mlx.mlx_fast_metal_kernel_free(self.pv_heads);
        }
    };
    pub fn init() !GatherAttn {
        const qk = try buildKernel("dsv41_attn_qk", &.{ "q", "kw", "comp", "picks", "meta" }, &.{"s"}, ATTN_QK_SOURCE, MPP_HEADER);
        errdefer _ = mlx.mlx_fast_metal_kernel_free(qk);
        const sm = try buildKernel("dsv41_attn_sm", &.{ "s", "picks", "sink", "meta", "scal" }, &.{"p"}, ATTN_SM_SOURCE, "");
        errdefer _ = mlx.mlx_fast_metal_kernel_free(sm);
        const qk_t = try buildKernel("dsv41_attn_qk_t", &.{ "q", "kw", "comp", "picks", "meta", "qt" }, &.{"s"}, qtail.attn_qk_t_source, MPP_HEADER);
        errdefer _ = mlx.mlx_fast_metal_kernel_free(qk_t);
        // attn_core.zig: pv's text at 64 output columns a threadgroup, derived from the stock one here (a missed
        // statement refuses the load by name), for its fresh launch and the ring's twins.
        const pv_src = try acore.derivePv64(std.heap.page_allocator, ATTN_PV_SOURCE);
        defer std.heap.page_allocator.free(pv_src);
        const pv_ins = [_][*:0]const u8{ "p", "kw", "comp", "picks", "meta", "periods" };
        const pv = try buildKernel("dsv41_attn_pv64", &pv_ins, &.{"o"}, pv_src.ptr, MPP_HEADER);
        errdefer _ = mlx.mlx_fast_metal_kernel_free(pv);
        // MLX_SERVE_DSV41_FLASH_ATTN (flash_attn.zig): the flash kernel and its heads-region twin (a missed anchor
        // refuses the load by name).
        // MLX_SERVE_DSV41_FLASH_TRIM / MLX_SERVE_DSV41_FLASH_PSUM: the same text under their defines (`fa.header`).
        const fh = fa.header();
        const flash: ?mlx.mlx_fast_metal_kernel = if (fa.ps().mode == .on) try buildKernel(fa.kernelName(false), &FLASH_INS, &.{"o"}, fa.source, fh) else null;
        errdefer if (flash) |k| {
            _ = mlx.mlx_fast_metal_kernel_free(k);
        };
        const flash_heads: ?mlx.mlx_fast_metal_kernel = if (fa.ps().mode == .on) blk: {
            const t = try fa.regionTwin(std.heap.page_allocator, std.mem.span(fh));
            defer std.heap.page_allocator.free(t);
            break :blk try buildKernel(fa.kernelName(true), &(FLASH_INS ++ [_][*:0]const u8{ "dep", "soff", "o_dst", "dep2" }), &.{"carrier"}, t.ptr, fh);
        } else null;
        errdefer if (flash_heads) |k| {
            _ = mlx.mlx_fast_metal_kernel_free(k);
        };
        return .{ .qk = qk, .sm = sm, .qk_t = qk_t, .pv = pv, .flash = flash, .flash_heads = flash_heads, .ring = try RingTwins.init(pv_src) };
    }

    pub fn deinit(self: *GatherAttn) void {
        _ = mlx.mlx_fast_metal_kernel_free(self.qk);
        _ = mlx.mlx_fast_metal_kernel_free(self.sm);
        _ = mlx.mlx_fast_metal_kernel_free(self.pv);
        _ = mlx.mlx_fast_metal_kernel_free(self.qk_t);
        self.ring.deinit();
        if (self.flash) |k| _ = mlx.mlx_fast_metal_kernel_free(k);
        if (self.flash_heads) |k| _ = mlx.mlx_fast_metal_kernel_free(k);
    }
};

/// The indexer's scores `[L, nb]`: sum over heads of weight * relu(q_h . k_n),
/// a weight being its projection in f32 times `wsc`, keys read in their cached
/// dtype, -inf past the groups row l's query sees ((p0 + l + 1) / ratio).
/// meta = {p0, ratio}.
pub const IDX_SCORE_SOURCE = kernelSource("plugins/deepseek_v41/kernels/idx_score.metal");

/// `IDX_SCORE_SOURCE` for a wide block: one threadgroup a (query, KT-key tile), its four simdgroups
/// each KT/4 keys x every head on 8x8 matrix ops over the keys staged in threadgroup memory; a head
/// tile is relu'd, weighted and summed as it completes, so no [L, IH, nb] scratch. A tile the query
/// cannot see is -inf without the work. `q` arrives in the keys' dtype: the rope kernel rounded it
/// to that dtype before widening, so the cast is exact.
pub const IDX_TILE_SOURCE = kernelSource("plugins/deepseek_v41/kernels/idx_tile.metal");

/// Multi-row `IDX_TILE_SOURCE` on NAX `matmul2d`: one threadgroup scores BM query rows against BN keys
/// staged once in threadgroup memory across all index heads, accumulating `w * relu(q_h . k)` in f32.
pub const IDX_NAX_SOURCE = kernelSource("plugins/deepseek_v41/kernels/idx_nax.metal");

/// Router logits `[L, E]` in f32 from bf16 rows: one simdgroup an expert,
/// 8 inputs a lane per step.
pub const GATE_SOURCE = kernelSource("plugins/deepseek_v41/kernels/gate.metal");

/// One row a threadgroup, one expert a thread: sqrt-softplus scores, the
/// bias-picked top K (lowest index on ties), their scores normalized
/// (NORM) and scaled.
pub const ROUTE_SOURCE = kernelSource("plugins/deepseek_v41/kernels/route.metal");

/// `x` [L, K] f32 times dense rows `w` [N, K] (any float dtype) in f32,
/// RPS rows a simdgroup: the product the reference computes after widening w.
pub const DENSE_F32X_SOURCE = kernelSource("plugins/deepseek_v41/kernels/dense_f32x.metal");
const dense_f32x_rps = 4;

/// The K largest of each row of `x` [L, n] f32 (K <= n), as their indices in
/// ascending order, ties to the lower index: a radix select of the order-
/// preserving uint keys, 8 bits a pass, then one pass writing every key above
/// the threshold and the first ties. One threadgroup a row.
pub const TOPK_SOURCE = kernelSource("plugins/deepseek_v41/kernels/topk.metal");

pub const TOPK_HEADER = kernelSource("plugins/deepseek_v41/kernels/topk_header.metal");

/// `hcSplit`'s projection: per row, the 24 mixing logits of the flattened
/// stream, rms-scaled, times scale plus base. One threadgroup an R-row x M-mix
/// tile, so each fn and stream load serves the tile; every (row, mix) dot keeps
/// `HC_STAGE_SOURCE`'s order (thread tid the terms k = tid + c * TG in c order,
/// one simd sum, the simdgroups in order), which is what makes the two bit-equal.
pub const HC_MIX_SOURCE = kernelSource("plugins/deepseek_v41/kernels/hc_mix.metal");

/// `HC_MIX_SOURCE`'s tile: rows a threadgroup, and the mixes a threadgroup
/// (the largest of these that divides the mix count).
const hc_mix_rows = 4;
// The pfkern switches' one-time engagement lines (first use a process; no per-call output).
var ced_lazy_logged: std.atomic.Value(bool) = .init(false);
var hc_expand_norm_logged: std.atomic.Value(bool) = .init(false);
var woa_join_logged: std.atomic.Value(bool) = .init(false);
const hc_mix_cols = [_]usize{ 6, 4, 3, 2, 1 };

/// One hyper-connection stage as two kernels. The staggered collapse reads the PREVIOUS mix (`cpre`), so in
/// `HC_STAGE_SOURCE` threadgroup 0 collapses and rms-norms the stream without waiting for this stage's
/// mixes, while threadgroups 1..MIX each take one mix's dot; the FFN side rebuilds the stream from the
/// block output in every threadgroup and threadgroup 0 stores it. The split (`HC_SPLIT_SOURCE`) is read
/// only later, so the next matmul runs beside it.
const HC_STAGE_HEAD = kernelSource("plugins/deepseek_v41/kernels/hc_stage_head.metal");

/// The stream is `x` itself.
const HC_STAGE_LOAD_PLAIN = kernelSource("plugins/deepseek_v41/kernels/hc_stage_load_plain.metal");

/// The stream is `hcExpand(x, y, previous split)`, rounded to T where the expand rounds it.
const HC_STAGE_LOAD_EXPAND = kernelSource("plugins/deepseek_v41/kernels/hc_stage_load_expand.metal");

const HC_STAGE_TAIL = kernelSource("plugins/deepseek_v41/kernels/hc_stage_tail.metal");

/// The hc split of the mixes `z` (pre = sigmoid + eps, post = 2 sigmoid, Sinkhorn comb); one simdgroup a row.
pub const HC_SPLIT_SOURCE = kernelSource("plugins/deepseek_v41/kernels/hc_split.metal");

pub const HC_STAGE_SOURCE = HC_STAGE_HEAD ++ HC_STAGE_LOAD_PLAIN ++ HC_STAGE_TAIL;
pub const HC_STAGE_X_SOURCE = HC_STAGE_HEAD ++ HC_STAGE_LOAD_EXPAND ++ HC_STAGE_TAIL;
pub const HC_STAGE_INS = [_][*:0]const u8{ "x", "cpre", "w", "fn", "scale", "base", "eps" };
pub const HC_STAGE_X_INS = [_][*:0]const u8{ "x", "y", "spost", "scomb", "cpre", "w", "fn", "scale", "base", "eps" };
pub const HC_STAGE_OUTS = [_][*:0]const u8{ "h_out", "z" };
pub const HC_STAGE_X_OUTS = [_][*:0]const u8{ "h_out", "z", "x1" };

/// The hc split (pre = sigmoid + eps, post = 2 sigmoid, Sinkhorn comb; one simdgroup), then the stream collapsed with
/// `cpre` (f32, rounded to T like `hcCollapse`) and rms-normed like MLX's
/// `rms_norm`. One threadgroup a row.
pub const HC_NORM_SOURCE = kernelSource("plugins/deepseek_v41/kernels/hc_norm.metal");

/// R affine rows of one bank against `x` (K wide), across one simdgroup:
/// a lane's x chunk is prescaled by 2^-(BITS i) so a packed value is masked,
/// never shifted, and each group adds scale * sum(x q) + bias * sum(x).
/// MX: mxfp8 rows (BITS 8, GS 32: e4m3 bytes, an e8m0 exponent a group, `bi` unread).
pub const MOE_HEADER = gather_qmv.GQMV_AFFINE_HEADER ++ mxfp8_qmv.HEADER ++ kernelSource("plugins/deepseek_v41/kernels/moe_header.metal");

/// One token's routed gate+up (the fused bank: expert e's up rows sit N rows
/// after its gate rows) and, as slot TOPK, the shared expert's; RPS rows a
/// simdgroup. Each accumulator rounds to T where `gather_qmm` writes it, then
/// `clampedSwiglu` times the slot's routing weight (1 for the shared) in f32.
pub const MOE_GU_SOURCE = kernelSource("plugins/deepseek_v41/kernels/moe_gu.metal");

/// One token's routed down projections summed in f32 in slot order, plus the
/// shared expert's (`withShared`), then the hc expand (`hcExpand`) into the
/// new stream; RPS rows a simdgroup. Every rounding where the composed path
/// takes it.
pub const MOE_DN_SOURCE = kernelSource("plugins/deepseek_v41/kernels/moe_dn.metal");

/// `MOE_GU_SOURCE` and `MOE_DN_SOURCE` with the routed rows in GGUF expert banks, decoded by the GGUF blocks' own
/// decoders (`gguf_kernels.pluginKernel`, one build per type); every rounding where theirs takes it.
pub const MOE_GU_GGUF_SOURCE = kernelSource("plugins/deepseek_v41/kernels/moe_gu_gguf.metal");
pub const MOE_DN_GGUF_SOURCE = kernelSource("plugins/deepseek_v41/kernels/moe_dn_gguf.metal");

/// A prefill MoE call's SwiGLU, one element a thread: row `r` of the fused
/// gate+up gather `y` (`[n, 2N]`, gate then up) times its routing weight, the
/// f32 math of `clampedSwiglu` in its order, rounded once to T.
pub const MOE_ACT_SOURCE = kernelSource("plugins/deepseek_v41/kernels/moe_act.metal");

/// A prefill MoE call's combine, one element a thread: the row's K sorted down
/// rows (`inv` names them) summed in f32 plus the shared expert, rounded once to
/// T; what unsort, the f32 sum over K and `addShared` did in five passes.
pub const MOE_COMBINE_SOURCE = kernelSource("plugins/deepseek_v41/kernels/moe_combine.metal");

pub const MOE_ACT_INS = [_][*:0]const u8{ "y", "wts", "lim" };
pub const MOE_COMBINE_INS = [_][*:0]const u8{ "dn", "inv", "sh" };

/// One output element a thread: rows of ROW elements, the last RD of each
/// D-wide vector roped (MLX `fast::rope`'s traditional pairs and math), then
/// QK's activation round trip over blocks inside one simdgroup (`Qat`:
/// 1 fp8 / 32 / ue8m0, 2 fp4 / 32 / ue8m0, 3 fp4 / 16 / e4m3), rounded to
/// T, written as OT.
pub const ROPE_TAIL_SOURCE = kernelSource("plugins/deepseek_v41/kernels/rope_tail.metal");

/// e4m3 encode/decode exactly as MLX's `fp8_e4m3` (which takes it from
/// PyTorch's `Float8_e4m3fn`): saturating, round to nearest even.
pub const FP8_HEADER = kernelSource("plugins/deepseek_v41/kernels/fp8_header.metal");

/// `kvRow` after its projection, one threadgroup (D threads) a row: MLX's
/// rms_norm, the tail rope, then (QAT) the fp8 / 32 / ue8m0 round trip.
pub const KV_ROW_SOURCE = kernelSource("plugins/deepseek_v41/kernels/kv_row.metal");

pub fn buildKernel(name: [*:0]const u8, ins: []const [*:0]const u8, outs: []const [*:0]const u8, src: [*:0]const u8, header: [*:0]const u8) !mlx.mlx_fast_metal_kernel {
    const iv = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new(name, iv, ov, src, header, true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    return k;
}

pub const IDX_INS = [_][*:0]const u8{ "q", "keys", "w", "meta", "wsc" };

pub fn buildIdxScoreKernel() !mlx.mlx_fast_metal_kernel {
    return buildKernel("dsv41_index_scores", &IDX_INS, &.{"scores"}, IDX_SCORE_SOURCE, "");
}

pub fn buildIdxNaxKernel() !mlx.mlx_fast_metal_kernel {
    return buildKernel("dsv41_index_nax", &IDX_INS, &.{"scores"}, IDX_NAX_SOURCE, dkern.attn.HEADER);
}

pub const ATTN_INS = [_][*:0]const u8{ "q", "ring", "comp", "topk", "sink", "meta", "scal" };
pub const ATTN_SOFTMAX_INS = [_][*:0]const u8{ "lw", "lc", "topk", "sink", "meta", "scal" };
pub const ATTN_DEC_INS = ATTN_INS ++ [_][*:0]const u8{"periods"};
pub const ATTN_MERGE_INS = [_][*:0]const u8{ "pacc", "pm", "pl", "sink", "meta", "periods" };

/// A two-Mac pair's share of the trunk: the worker runs layers [lo, hi), the host every other one.
/// A cut never splits what layers share (`pairCutOk`), and the worker holds no Engram layer.
pub const Pair = struct {
    lo: usize,
    hi: usize,
    worker: bool,

    pub fn holds(p: Pair, li: usize) bool {
        return (li >= p.lo and li < p.hi) == p.worker;
    }
};

/// Process-wide under `-Dunits` (sdk/util/shared.zig): one copy in the host.
const ClusterHooksState = struct {
    /// Host: hands one step's stream `[L, hc, dim]` and mix `[L, hc]` to the worker at `Pair.lo` and
    /// returns both as they stand after `Pair.hi` (caller frees); `snap`: the host snapshots when
    /// the step ends, so the worker does too; `verify`: a DSpark verify chunk, so the worker arms
    /// the same rollback anchors. Set by distributed.zig.
    pair_exchange: ?*const fn (x: A, pre: A, p0: usize, snap: bool, verify: bool) anyerror![2]A = null,
    /// Tensor parallel: every rank's partial `x` summed, lazily (caller frees). Set by distributed.zig on every rank.
    tp_sum: ?*const fn (x: A) anyerror!A = null,
    /// Tensor parallel: every rank's `x` stacked on axis 0 in rank order, lazily (caller frees); the shapes match. Set
    /// by distributed.zig on every rank.
    tp_gather: ?*const fn (x: A) anyerror!A = null,
    /// Tensor parallel, rank 0: one step's ids at `p0` to the other ranks before its forward is built; `snap`: the
    /// step ends at the armed snapshot; `all`: every row's logits; `images`: the rows its image positions take
    /// (`chunkImageRows`, evaluated). Set by distributed.zig.
    tp_step: ?*const fn (ids: []const u32, p0: usize, snap: bool, all: bool, verify: bool, gen: u64, images: ?A) anyerror!void = null,
    /// Tensor parallel, rank 0: true once the other ranks will run one more decode step on the state `gen` they last
    /// stepped, standing at `n`, its token rank 0's gathered on the GPU (`tpToken`); false when they cannot follow it
    /// and the step goes with its id (`tp_step`). Set by distributed.zig when every worker has a bell.
    tp_pipe: ?*const fn (gen: u64, n: usize) anyerror!bool = null,
    /// Tensor parallel, rank 0, a sharded draft: the states `gens` at `p0s[k]` draft from `t1s[k]`.
    tp_draft: ?*const fn (gens: []const u64, p0s: []const usize, t1s: []const u32) anyerror!void = null,
    /// Tensor parallel, rank 0: one batched step over the states `gens`, each from `p0s[k]` with `chunks[k]`.
    tp_batch: ?*const fn (gens: []const u64, p0s: []const usize, chunks: []const []const u32, verify: bool) anyerror!void = null,
    /// Tensor parallel, rank 0: the state `gen` is gone.
    tp_free: ?*const fn (gen: u64) void = null,
    /// Tensor parallel, rank 0: a snapshot read from disk, as the cache tensors of `tpLoadPlan` in order.
    tp_load: ?*const fn (id: u64, ids: []const u32, tensors: []const A) anyerror!void = null,
    /// Tensor parallel, rank 0: a snapshot moved, appeared or went (`SnapOp`).
    tp_snap: ?*const fn (op: SnapOp, a: u64, b: u64) void = null,
};

/// What rank 0 did with a snapshot, for the other ranks to do with their copy: `take` (state `a`'s snapshot kept as
/// id `b`), `restore` (id `a` made state `b`), `clone` (id `a` copied to id `b`), `free` (id `a`).
pub const SnapOp = enum(i32) { take, restore, clone, free, capture };
pub const clusterHooks_shared = @import("../../sdk/util/shared.zig").Shared(ClusterHooksState, "dsv41_cluster", .{});
pub inline fn clusterHooks() *ClusterHooksState {
    return clusterHooks_shared.get();
}

/// The highest set bit of `mask` at or below `l`, or -1.
fn latestBit(mask: u64, l: usize) i64 {
    var j: i64 = @intCast(l);
    while (j >= 0) : (j -= 1) if ((mask >> @intCast(j)) & 1 != 0) return j;
    return -1;
}

/// Whether a pair may cut the trunk before layer `x`: no compressed layer at or past it reads
/// compressed rows, index picks or candidate blocks made below it.
pub fn pairCutOk(c: anytype, x: usize) bool {
    const n = c.num_hidden_layers;
    if (x == 0 or x == n) return true;
    if (x > n) return false;
    const cand = c.dsv41_candidate_source;
    for (x..n) |l| {
        if (c.dsv4_compress_ratios[l] == 0) continue;
        if (latestBit(c.dsv41_kv_sources, l) < x or latestBit(c.dsv41_index_sources, l) < x) return false;
        if (cand >= 0 and x > cand and l > cand and (c.dsv41_index_sources >> @intCast(l)) & 1 != 0) return false;
    }
    return true;
}

fn engramIn(c: anytype, lo: usize, hi: usize) bool {
    for (c.dsv41_engram_layers[0..c.dsv41_n_engram_layers]) |l| if (l >= lo and l < hi) return true;
    return false;
}

/// The worker's layers: the longest valid run holding no Engram layer that stays within its
/// share of the two Macs' free memory (`mine`, `theirs`, any unit), else the shortest one.
pub fn pairRange(c: anytype, mine: u64, theirs: u64) ?[2]usize {
    const n = c.num_hidden_layers;
    const share = @as(f64, @floatFromInt(n)) * @as(f64, @floatFromInt(theirs)) / @as(f64, @floatFromInt(@max(mine + theirs, 1)));
    var best: ?[2]usize = null;
    for (0..n) |a| {
        if (!pairCutOk(c, a)) continue;
        for (a + 1..n + 1) |b| {
            if (!pairCutOk(c, b) or engramIn(c, a, b)) continue;
            const len: f64 = @floatFromInt(b - a);
            const cur = best orelse {
                best = .{ a, b };
                continue;
            };
            const cur_len: f64 = @floatFromInt(cur[1] - cur[0]);
            const fits = len <= share;
            const cur_fits = cur_len <= share;
            if ((fits and (!cur_fits or len > cur_len)) or (!fits and !cur_fits and len < cur_len)) best = .{ a, b };
        }
    }
    return best;
}

/// The pack's tensors as the engine's loader reads a V4.1 pack: the text prefix stripped, a tensor two shards carry
/// from the shard the index names, the vision tower only on `vision` (its unread split copies never), the Engram
/// projections kept beside its tables.
pub fn loadPack(io: std.Io, gpa: std.mem.Allocator, dir: []const u8, vision: bool) !Weights {
    var w = try weights_load.loadWeightsOpt(io, gpa, dir, .{ .vision = vision, .dsv41 = true, .skip = &visionUnread });
    errdefer w.deinit();
    const path = try std.fmt.allocPrintSentinel(gpa, "{s}/engram/engram-residents.safetensors", .{dir}, 0);
    defer gpa.free(path);
    std.Io.Dir.accessAbsolute(io, path, .{}) catch return w;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    try weights_load.loadSafetensorsFile(gpa, &w, path, s, .{});
    return w;
}

/// The vision tower's split copies (`attn.q_proj` / `k_proj` / `v_proj`, `mlp.gate_proj` / `up_proj`) a repack ships
/// beside the fused `attn.wqkv` and `mlp.w1` the tower reads (vision.zig): never read, so never loaded.
pub fn visionUnread(key: []const u8) bool {
    const k = if (std.mem.startsWith(u8, key, weights_load.dsv41_text_prefix)) key[weights_load.dsv41_text_prefix.len..] else key;
    if (!std.mem.startsWith(u8, k, "vision.blocks.")) return false;
    for ([_][]const u8{ ".attn.q_proj.", ".attn.k_proj.", ".attn.v_proj.", ".mlp.gate_proj.", ".mlp.up_proj." }) |part| {
        if (std.mem.indexOf(u8, k, part) != null) return true;
    }
    return false;
}
pub const InitOpts = struct {
    /// The activation dtype; tests run f32 against the f32 reference.
    act: mlx.mlx_dtype = .bfloat16,
    /// Load the DSpark stages when the checkpoint ships them.
    dspark: bool = false,
    /// This process's share of a two-Mac pair.
    pair: ?Pair = null,
    /// Tensor parallel: the weights hold this rank's slice of every expert and attention head (`Shard.axis`). Every
    /// rank runs the whole forward and sums its attention and MoE outputs with the others (`ClusterHooksState.tp_sum`);
    /// rank 0 hands each step's ids to the others (`tp_step`, `tpWorkerStep`). Each rank projects its rows of the
    /// logits and rank 0 gathers them (`head_part`).
    tp: ?Shard = null,
    /// How the tensor sums carry their parts: rank 0's `tpSumWanted`, the same on every rank.
    tp_sum: TpSumMode = .auto,
    /// Tensor parallel: the weights hold this rank's slice of the DSpark stages too (`Shard.stages`), so every rank
    /// loads them and drafts with rank 0, summing each stage's attention and MoE; the Markov head splits by vocabulary
    /// rows as the LM head does, and each Markov step gathers every rank's best row (`vocabArgmax`).
    draft_shard: bool = false,
    /// A dense head served 8-bit (affine, g64): half the bytes every token reads. Lossy.
    head_8bit: bool = false,
    /// The routed experts stream from the pack's bank (`Dsv41Model.streamed`, bound after the load).
    streamed_experts: bool = false,
    /// The pack's directory, where the Engram tables are read (a worker reads none).
    pack_dir: ?[]const u8 = null,
    /// The outside quant plugin that reads the weights the pack stores in its format (`outside.Format.open`).
    quant: ?*const outside.Format = null,
    /// A pair worker exact serves (`Dsv41Model.exact_pair_ok`): the gate's single-process worker.
    exact_pair_ok: bool = false,
};

pub fn init(gpa: std.mem.Allocator, whole: *const Config, w: *Weights, s: S, opts: InitOpts) !*Dsv41Model {
    var sliced = whole.*;
    // A streamed bank reads whole experts and only rank 0 opens one; a split's ranks hold half of each.
    if (opts.tp != null and opts.streamed_experts) return error.Dsv41TpStreamedExperts;
    // An MLX pack's stream opens slot rows for every routed layer, where a layer split bills each Mac its share.
    if (opts.pair != null and opts.streamed_experts and opts.quant == null) return error.Dsv41PairStreamedExperts;
    // A split slices the weights as MLX arrays; an outside plugin's stay whole.
    if (opts.tp != null and opts.quant != null) return error.Dsv41TpOutsideQuant;
    if (opts.tp) |t| {
        sliced.moe_intermediate_size /= t.size;
        sliced.num_attention_heads /= t.size;
        sliced.dsv4_o_groups /= t.size;
    }
    const cfg = &sliced;
    const m = try gpa.create(Dsv41Model);
    errdefer gpa.destroy(m);
    const n_layers = cfg.num_hidden_layers;
    // A tensor split's rank 0 holds the DSpark stages whole and drafts alone, unless every rank holds its slice of them.
    const n_stages: usize = if (opts.dspark and (opts.tp == null or opts.tp.?.rank == 0 or opts.draft_shard) and cfg.dsv4_dspark_block_size > 0 and stagesShipped(LoadedHas{ .w = w }, opts.quant != null))
        cfg.dsv4_n_compress_ratios - n_layers
    else
        0;
    m.* = .{
        .gpa = gpa,
        .s = s,
        .cfg = cfg.*,
        .act = opts.act,
        .embed = undefined,
        .head = undefined,
        .norm = undefined,
        .layers = try gpa.alloc(Layer, n_layers + n_stages),
        .n_layers = n_layers,
        .vocab = cfg.vocab_size,
        .rope_plain = undefined,
        .rope_yarn = undefined,
        .attn_dec_kernel = try buildKernel("dsv41_attn_decode", &ATTN_DEC_INS, &.{"out"}, ATTN_DEC_SOURCE, UNROPE_HEADER),
        .attn_split_kernel = try buildKernel("dsv41_attn_split", &ATTN_INS, &.{ "pacc", "pm", "pl" }, ATTN_SPLIT_SOURCE, ""),
        .attn_merge_kernel = try buildKernel("dsv41_attn_merge", &ATTN_MERGE_INS, &.{"out"}, ATTN_MERGE_SOURCE, UNROPE_HEADER),
        .attn_softmax_kernel = try buildKernel("dsv41_attn_softmax", &ATTN_SOFTMAX_INS, &.{ "pw", "pc" }, ATTN_SOFTMAX_SOURCE, ""),
        .attn_f16 = attnF16At(lev.get(.ATTN_F16), device.naxAvailable()),
        .idx_score_kernel = try buildIdxScoreKernel(),
        .idx_tile_kernel = try buildKernel("dsv41_index_tile", &IDX_INS, &.{"scores"}, IDX_TILE_SOURCE, ""),
        .gate_kernel = try buildKernel("dsv41_gate", &.{ "x", "w" }, &.{"logits"}, GATE_SOURCE, ""),
        .topk_kernel = try buildKernel("dsv41_topk", &.{"x"}, &.{"out"}, TOPK_SOURCE, TOPK_HEADER),
        .dense_f32x_kernel = try buildKernel("dsv41_dense_f32x", &.{ "x", "w" }, &.{"out"}, DENSE_F32X_SOURCE, ""),
        .route_kernel = try buildKernel("dsv41_route", &.{ "logits", "bias", "scal" }, &.{ "idx", "wts" }, ROUTE_SOURCE, ""),
        .hc_mix_kernel = try buildKernel("dsv41_hc_mix", &.{ "x", "fn", "scale", "base", "eps" }, &.{"z"}, HC_MIX_SOURCE, ""),
        .hc_norm_kernel = try buildKernel("dsv41_hc_norm", &.{ "z", "x", "cpre", "w", "eps" }, &.{ "pre", "post", "comb", "h_out" }, HC_NORM_SOURCE, ""),
        .hc_stage_kernel = try buildKernel("dsv41_hc_stage", &HC_STAGE_INS, &HC_STAGE_OUTS, HC_STAGE_SOURCE, ""),
        .hc_stage_x_kernel = try buildKernel("dsv41_hc_stage_x", &HC_STAGE_X_INS, &HC_STAGE_X_OUTS, HC_STAGE_X_SOURCE, ""),
        .hc_split_kernel = try buildKernel("dsv41_hc_split", &.{ "z", "eps" }, &.{ "pre", "post", "comb" }, HC_SPLIT_SOURCE, ""),
        .rope_kernel = try buildKernel("dsv41_rope_tail", &.{ "x", "periods", "off", "scal" }, &.{"out"}, ROPE_TAIL_SOURCE, FP8_HEADER),
        .rope_tail_only_kernel = try buildKernel("dsv41_rope_tail_only", &.{ "x", "periods", "off", "scal" }, &.{"out"}, qtail.rope_tail_only_source, ""),
        .kv_row_kernel = try buildKernel("dsv41_kv_row", &.{ "x", "w", "periods", "off", "eps" }, &.{"out"}, KV_ROW_SOURCE, FP8_HEADER),
        .engram_kernel = try buildKernel("dsv41_engram", &ENGRAM_INS, &.{"out"}, ENGRAM_SOURCE, ""),
        .moe_gu_kernel = try buildKernel("dsv41_moe_gu", &MOE_GU_INS, &.{"out"}, MOE_GU_SOURCE, MOE_HEADER),
        .moe_dn_kernel = try buildKernel("dsv41_moe_dn", &MOE_DN_INS, &.{"out"}, MOE_DN_SOURCE, MOE_HEADER),
        .moe_act_kernel = try buildKernel("dsv41_moe_act", &MOE_ACT_INS, &.{"out"}, MOE_ACT_SOURCE, ""),
        .moe_combine_kernel = try buildKernel("dsv41_moe_combine", &MOE_COMBINE_INS, &.{"out"}, MOE_COMBINE_SOURCE, ""),
    };
    m.pair = opts.pair;
    m.tp = opts.tp;
    m.tp_sum = opts.tp_sum;
    m.draft_shard = opts.draft_shard and opts.tp != null and n_stages > 0;
    m.streamed_experts = opts.streamed_experts;
    m.quant = opts.quant;
    defer m.quant = null;
    if (device.naxAvailable()) m.attn_gather = try GatherAttn.init();
    const tp_worker = if (opts.tp) |t| t.rank != 0 else false;
    const worker = if (opts.pair) |p| p.worker else false;
    if (opts.pair) |p| if (p.worker and engramIn(cfg, p.lo, p.hi)) return error.DsvPairEngram;
    errdefer {
        freeRegions(m);
        m.freeQuant();
        for (m.engrams) |*e| {
            fusion.unwrap(e);
            e.table.close();
        }
        gpa.free(m.engrams);
        gpa.free(m.token_map);
        for (m.owned.items) |x| _ = mlx.mlx_array_free(x);
        m.owned.deinit(gpa);
        gpa.free(m.layers);
        _ = mlx.mlx_fast_metal_kernel_free(m.attn_dec_kernel);
        _ = mlx.mlx_fast_metal_kernel_free(m.attn_split_kernel);
        _ = mlx.mlx_fast_metal_kernel_free(m.attn_merge_kernel);
        _ = mlx.mlx_fast_metal_kernel_free(m.attn_softmax_kernel);
        if (m.attn_gather) |*g| g.deinit();
        _ = mlx.mlx_fast_metal_kernel_free(m.idx_score_kernel);
        _ = mlx.mlx_fast_metal_kernel_free(m.idx_tile_kernel);
        if (m.idx_nax_kernel) |k| _ = mlx.mlx_fast_metal_kernel_free(k);
        _ = mlx.mlx_fast_metal_kernel_free(m.gate_kernel);
        _ = mlx.mlx_fast_metal_kernel_free(m.route_kernel);
        _ = mlx.mlx_fast_metal_kernel_free(m.hc_mix_kernel);
        _ = mlx.mlx_fast_metal_kernel_free(m.topk_kernel);
        _ = mlx.mlx_fast_metal_kernel_free(m.dense_f32x_kernel);
        _ = mlx.mlx_fast_metal_kernel_free(m.hc_norm_kernel);
        _ = mlx.mlx_fast_metal_kernel_free(m.hc_stage_kernel);
        _ = mlx.mlx_fast_metal_kernel_free(m.hc_stage_x_kernel);
        _ = mlx.mlx_fast_metal_kernel_free(m.hc_split_kernel);
        _ = mlx.mlx_fast_metal_kernel_free(m.rope_kernel);
        _ = mlx.mlx_fast_metal_kernel_free(m.rope_tail_only_kernel);
        _ = mlx.mlx_fast_metal_kernel_free(m.kv_row_kernel);
        _ = mlx.mlx_fast_metal_kernel_free(m.engram_kernel);
        _ = mlx.mlx_fast_metal_kernel_free(m.moe_gu_kernel);
        _ = mlx.mlx_fast_metal_kernel_free(m.moe_dn_kernel);
        _ = mlx.mlx_fast_metal_kernel_free(m.moe_act_kernel);
        _ = mlx.mlx_fast_metal_kernel_free(m.moe_combine_kernel);
    }
    if (device.naxAvailable() and mlx.metalKernelsAvailable()) {
        m.idx_nax_kernel = try buildIdxNaxKernel();
    }
    if (worker) {
        m.embed = .{ .w = none };
        m.head = .{ .w = none };
        m.norm = none;
    } else {
        // A streamed bank's pack reads a bf16 table's rows at each lookup: its bytes go to the bank's slot rows.
        m.embed_tab = if (opts.streamed_experts and opts.pack_dir != null) ep.Table.open(gpa, opts.pack_dir.?, @intCast(cfg.vocab_size), @intCast(cfg.hidden_size)) catch null else null;
        errdefer if (m.embed_tab) |*t| t.close();
        if (m.embed_tab != null) {
            m.embed = .{ .w = none };
            if (getOpt(w, "embed.weight", .{})) |x| release(m, w, x);
            log.info("deepseek_v41: embedding rows read from the pack at each lookup, not resident\n", .{});
        } else m.embed = try getLin(m, w, cfg.hidden_size, "embed", .{});
        m.head = try getLin(m, w, cfg.hidden_size, "head", .{});
        if (m.head.ext != null) {
            if (tp_worker) m.head = .{ .w = none } else log.info("deepseek_v41: lm head on {s}, as shipped\n", .{opts.quant.?.name()});
        } else if (tp_worker) {
            m.head_part = try headPart(m, w, m.head, opts.tp.?, false, opts.head_8bit);
            m.head = .{ .w = none };
        } else {
            if (m.head.s.ctx == null) {
                if (opts.head_8bit) m.head = try quantizeLin(m, w, m.head, 8, 64);
                log.info("deepseek_v41: lm head {s}\n", .{if (opts.head_8bit) "requantized to 8-bit (MLX_SERVE_DSV41_HEAD8=0 keeps it dense)" else "dense, as shipped"});
            }
            if (opts.tp) |t| m.head_part = try headPart(m, w, m.head, t, true, opts.head_8bit);
        }
        if (opts.tp) |t| if (m.head_part) |p| {
            const bits: u32 = if (p.lin.s.ctx != null) p.lin.qp.bits else 16;
            log.info("deepseek_v41: tensor rank {d} of {d} projects lm head rows [{d}, {d}) of {d}, {d}-bit\n", .{ t.rank, t.size, p.lo, p.hi, m.vocab, bits });
        };
        m.norm = try ownCast(m, try getW(w, "norm.weight", .{}), m.act);
    }
    m.rope_plain = try buildRope(m, cfg.rope_theta, 0, 1, 0, 0);
    m.rope_yarn = try buildRope(m, cfg.dsv4_compress_rope_theta, if (cfg.rope_yarn) cfg.yarn_orig_max_pos else 0, cfg.yarn_factor, cfg.yarn_beta_fast, cfg.yarn_beta_slow);
    for (0..n_layers) |li| m.layers[li] = if (!m.held(li)) std.mem.zeroes(Layer) else try loadLayer(m, w, "layers", li, li);
    m.ced_split = cedSplit(cfg);
    try probeHcThreads(gpa, m);
    try hcFuseInit(gpa, m);
    try probeTopkThreads(gpa, m);
    if (mlx.streamIsGpu(s)) m.dec = try Dec.init(gpa, cfg);
    if (opts.tp != null and m.dec.moe_fp4 != null) for (&m.tp_units, 1..) |*u, R| {
        const r = ci(R);
        u.* = .{ .pre = try ownConst(m, &.{ r, 1, ci(cfg.hidden_size) }, .bfloat16, 0), .post = try ownConst(m, &.{ r, 1 }, .float32, 1), .comb = try ownConst(m, &.{ r, 1, 1 }, .float32, 0) };
    };
    try compileRegions(m);
    m.exact = exactWanted();
    m.exact_pair_ok = opts.exact_pair_ok;
    if (m.exact.on) {
        if (exactDeclines(m, s, opts)) |why| {
            log.err("deepseek_v41: MLX_SERVE_DSV41_EXACT refused at load: {s}, where a verify row cannot run its plain step's kernels; unset it to load\n", .{why});
            return error.Dsv41ExactUnserved;
        }
        m.exact.whole_row = !device.naxAvailable();
        var ab: [64]u8 = undefined;
        log.info("deepseek_v41: exact DSpark verify (MLX_SERVE_DSV41_EXACT) on {s} (NAX {any}): every verify row on its plain step's kernels (decode/plan.zig){s}; copy verifies cut to {d} drafts\n", .{ device.gpuArchitecture(&ab) orelse "?", device.naxAvailable(), if (m.exact.solo and !m.exact.whole_row) ", solo not served on NAX" else if (m.exact.solo) ", solo" else "", dkern.max_rows - 1 });
        if (!m.exact.whole_row) m.exact.solo = false;
    }
    if (n_stages > 0) {
        if (m.draft_shard and m.head_part == null) return error.Dsv41DraftShardNeedsVocabHead;
        for (0..n_stages) |si| m.layers[n_layers + si] = try loadLayer(m, w, "mtp", si, null);
        const last = n_stages - 1;
        const targets = cfg.dsv4_n_dspark_target_layers;
        const rank = cfg.dsv4_dspark_markov_rank;
        m.dspark = .{
            .main_proj = try getLin(m, w, cfg.hidden_size * targets, "mtp.0.main_proj", .{}),
            .main_norm = try ownCast(m, try getW(w, "mtp.0.main_norm.weight", .{}), m.act),
            .norm = try ownCast(m, try getW(w, "mtp.{d}.norm.weight", .{last}), m.act),
            // The release's names (`markov_w1`, the bigram embedding; `markov_w2`, its head) where the pack keeps them.
            .markov_embed = if (getOpt(w, "mtp.{d}.markov_head.markov_w1.weight", .{last}) != null) try ownDense(m, w, rank, "mtp.{d}.markov_head.markov_w1", .{last}, null) else try ownDense(m, w, rank, "mtp.{d}.markov_head.embed", .{last}, null),
            .markov_head = if (getOpt(w, "mtp.{d}.markov_head.markov_w2.weight", .{last}) != null) try markovHead(m, w, rank, "mtp.{d}.markov_head.markov_w2", .{last}) else try markovHead(m, w, rank, "mtp.{d}.markov_head.head", .{last}),
            .conf = try ownDense(m, w, cfg.hidden_size + rank, "mtp.{d}.confidence_head.proj", .{last}, .float32),
        };
        var vbuf: [std.fs.max_path_bytes]u8 = undefined;
        m.dspark.?.draft = try draftHeadFor(m, draftVocabPath(&vbuf, opts.pack_dir));
        m.n_mtp = n_stages;
        if (opts.tp) |t| log.info("deepseek_v41: tensor rank {d} of {d}: DSpark {s}\n", .{ t.rank, t.size, if (m.draft_shard) "stages and Markov head split, every rank drafts" else "drafts on rank 0 alone" });
        if (env.get(.DSPARK_PROFILE) != null) m.ds_prof = .{};
        m.ds_block = cfg.dsv4_dspark_block_size;
    }
    if (!worker) if (opts.pack_dir) |dir| try initEngram(m, w, dir);
    {
        const k: usize = cfg.num_experts_per_tok;
        var ks: [64]u32 = undefined;
        for (ks[0..k], 0..) |*v, i| v.* = @intCast(i);
        m.lhs_dn = try m.own(mlx.mlx_array_new_data(&ks, &[_]c_int{ 1, ci(k) }, 2, .uint32));
        @memset(ks[0..k], 0);
        m.lhs_gu = try m.own(mlx.mlx_array_new_data(&ks, &[_]c_int{ 1, ci(k) }, 2, .uint32));
    }
    try evalWeights(m);
    try dkern.fp8_codes.settle(m);
    try holdEngram(m);
    passSettle(m);
    try fusion.settle(m);
    try dkern.engram_ids.settle(m);
    // the gemv twin's launches for the indexer's linears compiled now, not in a request's first verify.
    if (mlx.streamIsGpu(s)) try warmTwin(m);
    // the gemv twin's launches for each Engram layer's plain wkv compiled now, not in a request's first
    // verify.
    if (mlx.streamIsGpu(s)) try warmEngramTwin(m);
    // The ring twins compiled now, not in a prompt's first wide layer (FLASH_ATTN on: the flash kernel and its heads
    // twin in their place).
    if (m.attn_gather != null) try warmRing(m);
    try warmGateGemmBf16(m);
    log.info("deepseek_v41: {d} layers, engram {d} layers, DSpark {d} stages{s}{s}\n", .{ n_layers, m.engrams.len, n_stages, if (opts.quant != null) ", weights on " else "", if (opts.quant) |q| q.name() else "" });
    if (fp4Decode(m) != null) log.info(lev.line(.MOE_FP4_NAX) ++ "\n", .{});
    if (dkern.fp8Fold() == 1) log.info(lev.line(.FP8_FOLD) ++ " (MLX_SERVE_DSV41_FP8_FOLD)\n", .{});
    if (m.layers.len > 0) {
        const ex = &m.layers[0].experts;
        const b = ex.gu orelse ex.gate;
        if (b.w.ctx != null) log.info("deepseek_v41: routed experts {t} bits={d} group={d}, per-expert scales gate={} up={} down={}\n", .{ b.qp.mode, b.qp.bits, b.qp.group_size, ex.scale[0] != null, ex.scale[1] != null, ex.scale[2] != null });
    }
    m.view.report();
    // MLX_SERVE_DSV41_PF_INT8: its plan's int8 trunk weights now; no prompt makes one
    try pfint8.trunkLoad(gpa, m);
    return m;
}

/// The Engram tables read into memory once (`MLX_SERVE_DSV41_ENGRAM_RESIDENT`) where they fit beside what the weights
/// hold, as the bill asked (`residentDiskBytes`); else read from disk per lookup. The info line names the choice.
fn holdEngram(m: *Dsv41Model) !void {
    if (m.engrams.len == 0) return;
    const set = try engram.residentSetting(lev.span(.ENGRAM_RESIDENT));
    var bytes: u64 = 0;
    for (m.engrams) |*e| bytes += e.table.tableBytes();
    const gb = @as(f64, @floatFromInt(bytes)) / 1e9;
    if (set == .off) return log.info("deepseek_v41: Engram tables ({d:.1} GB) read from disk per lookup (MLX_SERVE_DSV41_ENGRAM_RESIDENT=0)\n", .{gb});
    if (!engramRoom(bytes))
        return log.info("deepseek_v41: Engram tables ({d:.1} GB) read from disk per lookup: {d:.1} GB in use outside the file cache, past 7/8 of RAM with them\n", .{ gb, @as(f64, @floatFromInt(system.getNonFileMemBytes())) / 1e9 });
    const t0 = crt.monotonicMs();
    for (m.engrams, 0..) |*e, k| e.table.hold(32, set == .wired) catch |err| {
        for (m.engrams[0 .. k + 1]) |*h| h.table.unholdAll();
        return log.warn("deepseek_v41: Engram tables read from disk per lookup: holding them failed ({s})\n", .{@errorName(err)});
    };
    log.info("deepseek_v41: Engram tables held in memory: {d} tables, {d:.1} GB read in {d} ms{s}\n", .{ m.engrams.len, gb, crt.monotonicMs() - t0, if (set == .wired) ", wired" else "" });
}

/// `MLX_SERVE_DSV41_PF_PASS_SIZE`, at load once the Engram tables are held or not (`holdEngram`). On a resident bank
/// with no layer pair or tensor split, one MoE call takes every row of a prompt pass (`PASS_MOE_ROWS`; the engine sizes
/// the passes, `passRows`); with every Engram table held, no drive read is left for a lead to hide, so a chunk runs as
/// one pass (`extendCold`). One line names the choice.
fn passSettle(m: *Dsv41Model) void {
    if (!lev.onUnlessZero(.PF_PASS_SIZE)) return;
    const why: ?[]const u8 = if (m.streamed_experts) "a streamed bank" else if (m.pair != null) "a layer pair" else if (m.tp != null) "a tensor split" else null;
    if (why) |w| return log.info("deepseek_v41: MLX_SERVE_DSV41_PF_PASS_SIZE off: {s}\n", .{w});
    m.pass_plan = true;
    m.moe_rows = PASS_MOE_ROWS;
    var held = true;
    for (m.engrams) |*e| held = held and e.table.isHeld();
    m.pass_no_lead = held;
    log.info("deepseek_v41: MLX_SERVE_DSV41_PF_PASS_SIZE: one MoE call a prompt pass, {s}\n", .{if (held) "no lead pass (every Engram table held)" else "the lead pass kept (Engram rows read from the drive)"});
}

/// The narrowest pinned pass the plan cuts near-equal (`ModelConfig.passPrefillChunk`): the old cap. Under it the
/// engine's cut stands, its 512-row tail merge included.
pub const PASS_MIN_ROWS: usize = MOE_ROWS;

/// The engine's prompt chunk for `rows` prompt rows under `MLX_SERVE_DSV41_PF_PASS_SIZE`, no wider than `max` (the
/// load's widest pass, `ModelConfig.dsv41_pass_rows`): the fewest passes that fit, `ceil(rows / max)`, cut near-equal,
/// never full passes and a short tail. The cut is whole spans (`SPAN`) where that keeps the count and leaves the last
/// pass at least half a pass; else the exact quotient. `rows` 0: `max`. Depends only on `rows` and `max`.
pub fn passRows(rows: usize, max: usize) usize {
    const w = @max(max, 1);
    if (rows == 0) return w;
    if (rows <= w) return rows;
    const n = (rows + w - 1) / w;
    const even = (rows + n - 1) / n;
    const spans = (even + SPAN - 1) / SPAN * SPAN;
    if (spans <= w and (n - 1) * spans < rows and rows - (n - 1) * spans >= spans / 2) return spans;
    return even;
}

/// The widest prompt pass whose largest per-pass tensor (the query heads, `[rows, heads, head_dim]`; `wo_a`'s
/// `[rows, groups, o_lora_in]` is as wide) keeps its element count under 2^31, whole spans: past it a 32-bit index wraps.
pub fn passRowsLimit(config: anytype) u64 {
    const per_row: u64 = @max(@as(u64, config.num_attention_heads) * config.head_dim, 1);
    return ((@as(u64, 1) << 31) - 1) / per_row / SPAN * SPAN;
}

/// `MLX_SERVE_DSV41_PF_PASS_CEIL`'s cap on a memory-sized prompt pass's working set (its `prefillBytes` bill): past
/// it fresh allocations miss the pass's reserve and prefill slows. Measured A B B A on an M5 Ultra 512 GiB at 1M prompt
/// rows (the bill of its 39,680-row pass); the numbers are in the PF_PASS_CEIL section of the pull request adding it.
pub const PASS_KNEE_BYTES: u64 = 21_729 << 20;

/// `PASS_KNEE_BYTES` under `MLX_SERVE_DSV41_PF_PASS_CEIL` (default on); 0 (no cap, the memory-sized width) at `=0`.
pub fn passKneeBytes() u64 {
    return if (lev.onUnlessZero(.PF_PASS_CEIL)) PASS_KNEE_BYTES else 0;
}

/// Whether `MLX_SERVE_DSV41_PF_PASS_SIZE` serves a load, for its prompt bill (`prefillBytes`): `passSettle`'s
/// conditions as the engine's `ModelConfig` sees them (a resident bank, no layer pair, span or shard), or the plugin's
/// own `Config` (a resident bank), so the two bills stay one.
pub fn passPlanned(config: anytype) bool {
    const T = @TypeOf(config.*);
    if (comptime !@hasField(T, "dsv41_pass_rows")) {
        if (comptime !@hasField(T, "dsv41_streamed")) return false;
        return lev.onUnlessZero(.PF_PASS_SIZE) and !config.dsv41_streamed;
    }
    if (config.dsv41_pass_rows > 0) return true;
    if (!lev.onUnlessZero(.PF_PASS_SIZE) or !config.isDsv41()) return false;
    if (config.dist_dsv41 != null or config.dist_span != null or config.dist_shard != null) return false;
    return if (config.plugin) |b| !b.parsed.caps.streamed_weights else true;
}

/// Whether `bytes` of Engram fit beside what the box holds now outside the file cache: the weights are in, and the
/// pack's file pages a load leaves behind are reclaimable, not in use. The tables are host pages: RAM bounds them
/// here, while the GPU working set bounds the bill they joined (`residentDiskBytes`).
fn engramRoom(bytes: u64) bool {
    return engram.residentFits(system.getNonFileMemBytes(), bytes, system.getTotalMemBytes(), 0);
}

/// the gemv twin's served launches (gemv_twin.zig `served`) for the indexer's plain
/// linears (`rowLinear`'s), each launch shape compiled once.
fn warmTwin(m: *Dsv41Model) !void {
    for (m.layers[0..m.n_layers]) |*ly| if (ly.idx) |*iw| {
        if (iw.weights_proj.ext == null and iw.weights_proj.s.ctx == null) try gtwin.warm(m.s, iw.weights_proj.w);
        if (iw.wk) |*wk| if (wk.ext == null and wk.s.ctx == null) try gtwin.warm(m.s, wk.w);
    };
}
/// the gemv twin's served launches for each Engram layer's plain wkv (`engramWkv`'s), each
/// launch shape compiled once (the layers share one shape).
fn warmEngramTwin(m: *Dsv41Model) !void {
    for (m.engrams) |*e| if (e.wkv.ext == null and e.wkv.s.ctx == null) try gtwin.warm(m.s, e.wkv.w);
}
/// Every array the model reads, evaluated one layer at a time. A compiled region captures its layer's weights,
/// and a lazy load in its trace would read the weight from disk into a fresh buffer on every call.
fn evalWeights(m: *Dsv41Model) !void {
    var xs: std.ArrayList(A) = .empty;
    defer xs.deinit(m.gpa);
    for (m.layers) |*ly| {
        xs.clearRetainingCapacity();
        try collectArrays(m.gpa, &xs, ly.*);
        try evalAll(xs.items);
        try wireLoaded(m);
    }
    xs.clearRetainingCapacity();
    try collectArrays(m.gpa, &xs, .{ m.embed, m.head, m.head_part, m.norm, m.dspark });
    for (m.engrams) |e| try collectArrays(m.gpa, &xs, .{ e.wkv, e.qk });
    try evalAll(xs.items);
}

/// Wires what has loaded so far: the residency policy takes the new buffers into the set (the scheduler applies
/// it only after init), and a GPU command buffer makes the set resident. Until then the weights are ordinary
/// pages, and a pack near the RAM size had them compressed until the kernel killed the process.
fn wireLoaded(m: *const Dsv41Model) !void {
    _ = mlx.applyWiredPolicy();
    const one = mlx.mlx_array_new_float(1.0);
    defer _ = mlx.mlx_array_free(one);
    var o = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(o);
    try mlx.check(mlx.mlx_add(&o, one, one, m.s));
    try mlx.check(mlx.mlx_array_eval(o));
}

/// The arrays inside `v` (structs, optionals and arrays of them).
fn collectArrays(gpa: std.mem.Allocator, xs: *std.ArrayList(A), v: anytype) !void {
    const T = @TypeOf(v);
    if (T == A) {
        if (v.ctx != null) try xs.append(gpa, v);
        return;
    }
    if (T == outside.Weight) return collectArrays(gpa, xs, v.arrays());
    switch (@typeInfo(T)) {
        .@"struct" => |s| inline for (s.field_names) |name| try collectArrays(gpa, xs, @field(v, name)),
        .optional => if (v) |x| try collectArrays(gpa, xs, x),
        .array => for (v) |x| try collectArrays(gpa, xs, x),
        else => {},
    }
}

/// The prompt pass's working set over `floor`: a chunk runs one layer at a time over spans; the whole
/// chunk's stream (in and out), the picks layers hand down and the DSpark rows
/// stay live across layers, and one span at a time adds its gathered
/// compressed rows, attention scores and an indexer score block, one MoE call its transients.
/// State is the compressed caches per token plus the windows per layer.
pub fn prefillBytes(config: anytype, kv_per_token: u64, seq: u64, chunk: u64, floor: u64) u64 {
    const c: u64 = @min(chunk, @max(seq, 1));
    const span: u64 = @min(SPAN, c);
    const d: u64 = config.hidden_size;
    const hd: u64 = config.head_dim;
    const topk: u64 = config.dsv4_index_topk;
    const window: u64 = config.sliding_window;
    const cand_block: u64 = @max(config.dsv41_candidate_block_size, 1);
    const state = seq * kv_per_token + config.num_hidden_layers * (window + 16) * hd * 2;
    const held = c * (2 * config.dsv4_hc_mult * d * 2 + topk * 4 + seq / cand_block + config.dsv4_n_dspark_target_layers * d * 2);
    // The chunk's query heads and attention heads (grouped for `attnOut`) live for the layer; a span adds its scores
    // (f32) and probabilities (f16). Without the matrix units (`attnGather`) a span also gathers its selected rows and
    // the heads are roped and grouped in copies.
    const nax = device.naxAvailable();
    const proj = c * config.num_attention_heads * hd * 2 * @as(u64, if (nax) 2 else 4);
    const attn = proj + span * config.num_attention_heads * (window + topk) * 6 +
        if (nax) 0 else span * topk * hd * 4 * 2 + span * config.num_attention_heads * ((window + topk) * 2 + hd * 4 * 2);
    const idx_bytes = span * seq * 4 * 3;
    // A pair's gate/up rows, its activation and its down row, in the activation dtype (bf16); under the pass plan
    // (`passPlanned`) one call takes the chunk's every row.
    const moe_rows: u64 = if (passPlanned(config)) c else @min(c, MOE_ROWS);
    const moe_bytes = moe_rows * config.num_experts_per_tok * (3 * config.moe_intermediate_size + d) * 2;
    return (state + held + attn + idx_bytes + moe_bytes + wideEarlyBytes(config, c) + woaJoinBytes(config, c) + idxPassBytes(config, c) + pfint8.transientBytes(config, c, SPAN) + floor) * 5 / 4;
}
/// MLX_SERVE_DSV41_PF_IDX_PASS: an index layer's queries over the whole call (`wq_b`'s bf16 rows, the roped f32 queries
/// and their fp4 round trip's f32 copy) and its bf16 head weights, held through the layer's span loop; 0 off or for a
/// call no wider than a span.
fn idxPassBytes(config: anytype, rows: u64) u64 {
    const T = @TypeOf(config.*);
    if (comptime !@hasField(T, "dsv4_index_n_heads") or !@hasField(T, "dsv4_index_head_dim")) return 0;
    if (rows <= SPAN or !lev.onUnlessZero(.PF_IDX_PASS)) return 0;
    const ih: u64 = config.dsv4_index_n_heads;
    return rows * ih * (@as(u64, config.dsv4_index_head_dim) * (2 + 4 + 4) + 2);
}
/// a streamed bank's wide call of `rows` rows holds its early shared expert's evaluation through the MoE
/// stage (`wide_early.bytes`); 0 with no streamed bank or a call no wider than a span (the decode phase's bill: only wide
/// layers commit early).
fn wideEarlyBytes(config: anytype, rows: u64) u64 {
    const streamed_cfg = if (@hasField(@TypeOf(config.*), "dsv41_streamed")) config.dsv41_streamed else false;
    if (!streamed_cfg or rows <= SPAN) return 0;
    return wearly.bytes(rows, config.hidden_size, config.moe_intermediate_size);
}
/// the woa_join.zig: a wide layer's kept `wo_a` W_hat (every group's in x out halves); 0 for a call no
/// wider than a span (the decode phase's bill: only wide layers join their runs).
fn woaJoinBytes(config: anytype, rows: u64) u64 {
    if (rows <= SPAN) return 0;
    // An outside plugin's grouped `wo_a`: each group's decoded f16 weight, held across the layer's runs.
    return @as(u64, config.num_attention_heads) * config.head_dim * config.dsv4_o_lora_rank * 2;
}

/// The DSpark stages load when the pack ships them, unless `--no-mtp` or the model's `mtp` setting turn them off
/// (`applyModelSettings` folds both into `mtp_override`); V4's `MLX_SERVE_DSV4_DSPARK` turns them on either way.
pub fn dsparkWanted(cfg: *const Config, pair: ?Pair, mtp: ?bool) bool {
    // On a pair DSpark drafts on the host, from the target layers' rows: they must be its own.
    if (pair) |p| {
        if (p.worker) return false;
        for (cfg.dsv4_dspark_target_layers[0..cfg.dsv4_n_dspark_target_layers]) |t| if (t >= p.lo and t < p.hi) return false;
    }
    const ds = env.get(.MLX_SERVE_DSV4_DSPARK);
    return (mtp orelse true) or (ds != null and ds.?[0] != '0');
}

/// Whether a pack's weights hold DSpark's stages: the first stage's projection, or its norm when an outside quant
/// stores the projection in its own format. A load and a tensor plan share this test.
fn stagesShipped(names: anytype, quant: bool) bool {
    return names.has("mtp.0.main_proj.weight") or (quant and names.has("mtp.0.main_norm.weight"));
}

const LoadedHas = struct {
    w: *const Weights,

    fn has(self: LoadedHas, key: []const u8) bool {
        return self.w.get(key) != null;
    }
};

const IndexHas = struct {
    owners: *const weights_load.Owners,

    fn has(self: IndexHas, key: []const u8) bool {
        if (self.owners.contains(key)) return true;
        var buf: [96]u8 = undefined;
        const prefixed = std.fmt.bufPrint(&buf, "{s}{s}", .{ weights_load.dsv41_text_prefix, key }) catch return false;
        return self.owners.contains(prefixed);
    }
};

/// Whether the pack in `dir` ships the stages, read off its index before any weight loads (rank 0's tensor plan, which
/// must match what its load will find). A pack with no readable index loads every shard: the plan trusts its config.
/// The norm counts as well as the projection: whether an outside quant holds the pack is not known yet.
pub fn packShipsStages(io: std.Io, dir_path: []const u8) bool {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    var dir = std.Io.Dir.openDirAbsolute(io, dir_path, .{}) catch return true;
    defer dir.close(io);
    const owners = weights_load.indexOwners(io, arena.allocator(), dir) orelse return true;
    return stagesShipped(IndexHas{ .owners = &owners }, true);
}

/// What a load holds of the pack: its safetensors bytes less the Engram tables it preads and the tensors it
/// drops (the vision tower on a text load; the DSpark stages when they do not load; a tensor's copy in a shard the
/// index does not name for it), plus the Engram LRU and the partials' cache where the load allocates it.
pub fn residentDiskBytes(gpa: std.mem.Allocator, dir: []const u8, cfg: *const Config, mtp: ?bool, shards: u64) !u64 {
    var total = shards -| try droppedBytes(gpa, dir, dsparkWanted(cfg, null, mtp), cfg.has_vision);
    var tables: u64 = 0;
    var reads = true;
    for (cfg.dsv41_engram_layers[0..cfg.dsv41_n_engram_layers], 0..) |l, k| {
        var t = try engram.Table.open(gpa, dir, k, l, cfg.dsv41_engram_rows[k], cfg.dsv41_engram_head_dim);
        defer t.close();
        total -|= t.shardBytes();
        tables += t.tableBytes();
        reads = reads and dkern.engram_kvc.tableReads(&t);
    }
    // Tables the load will hold in memory (`holdEngram`) are resident.
    const held = tables > 0 and try engram.residentSetting(lev.span(.ENGRAM_RESIDENT)) != .off and
        engram.residentFits(total, tables, system.getTotalMemBytes(), mlx.maxRecommendedWorkingSet());
    if (held) total +|= tables;
    // Its rows' LRU (`MLX_SERVE_DSV41_ENGRAM_LRU_MB`) fills on every load.
    if (cfg.dsv41_n_engram_layers > 0) total +|= edec.billBytes(lev.span(.ENGRAM_LRU_MB));
    total +|= dkern.engram_kvc.billBytes(.{ .layers = cfg.dsv41_n_engram_layers, .held = held, .streamed = cfg.dsv41_streamed, .reads = reads });
    return total;
}

fn droppedBytes(gpa: std.mem.Allocator, dir_path: []const u8, dspark: bool, vision: bool) !u64 {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();
    // A `--mlx-gguf` set is its file: its loader keeps only what it serves.
    var dir = std.Io.Dir.cwd().openDir(io, dir_path, .{}) catch |e| return if (e == error.NotDir) 0 else e;
    defer dir.close(io);
    const raw = dir.readFileAlloc(io, "model.safetensors.index.json", a, .limited(64 << 20)) catch return 0;
    const idx = std.json.parseFromSliceLeaky(std.json.Value, a, raw, .{}) catch return 0;
    const wm = (if (idx == .object) idx.object.get("weight_map") else null) orelse return 0;
    if (wm != .object) return 0;
    var files: std.StringArrayHashMapUnmanaged(void) = .empty;
    for (wm.object.values()) |v| if (v == .string) try files.put(a, v.string, {});
    var total: u64 = 0;
    for (files.keys()) |name| {
        const f = dir.openFile(io, name, .{}) catch continue;
        defer f.close(io);
        var rb: [8192]u8 = undefined;
        var rs = f.reader(io, &rb);
        const len = rs.interface.takeInt(u64, .little) catch continue;
        if (len > 64 << 20) continue;
        const hdr = try a.alloc(u8, @intCast(len));
        rs.interface.readSliceAll(hdr) catch continue;
        const h = std.json.parseFromSliceLeaky(std.json.Value, a, hdr, .{}) catch continue;
        if (h != .object) continue;
        var it = h.object.iterator();
        while (it.next()) |e| {
            const key = e.key_ptr.*;
            const bare = if (std.mem.startsWith(u8, key, weights_load.dsv41_text_prefix)) key[weights_load.dsv41_text_prefix.len..] else key;
            const owner = wm.object.get(key);
            const foreign = owner != null and owner.? == .string and !std.mem.eql(u8, owner.?.string, name);
            if (!foreign and (vision or !weights_load.dsv41VisionKey(bare)) and (dspark or !std.mem.startsWith(u8, bare, "mtp."))) continue;
            const off = (if (e.value_ptr.* == .object) e.value_ptr.object.get("data_offsets") else null) orelse continue;
            if (off != .array or off.array.items.len != 2 or off.array.items[0] != .integer or off.array.items[1] != .integer) continue;
            total += @intCast(@max(off.array.items[1].integer - off.array.items[0].integer, 0));
        }
    }
    return total;
}

/// Engram for the pack in `dir`: the token map, the hash, and each layer's
/// table and projections. Without Engram layers in the config this is a no-op.
fn initEngram(m: *Dsv41Model, w: *Weights, dir: []const u8) !void {
    const c = &m.cfg;
    if (c.dsv41_n_engram_layers == 0) return;
    m.token_map = try engram.loadTokenMap(m.gpa, dir, c.vocab_size, c.dsv41_engram_compressed_vocab);
    if (c.dsv41_engram_pad_id >= m.token_map.len) return error.EngramTokenMap;
    m.hash = try engram.Hash.init(c, m.token_map[c.dsv41_engram_pad_id]);
    const n = c.dsv41_n_engram_layers;
    m.engrams = try m.gpa.alloc(EngramLayer, n);
    var opened: usize = 0;
    errdefer {
        for (m.engrams[0..opened]) |*e| e.table.close();
        m.gpa.free(m.engrams);
        m.engrams = &.{};
    }
    const cols = m.hash.?.cols();
    for (0..n) |k| {
        const l: usize = c.dsv41_engram_layers[k];
        // The re-split GGUF ships the product folded (`qk`, f32); the others the two vectors.
        var prod = mlx.mlx_array_new();
        if (getOpt(w, "layers.{d}.engram.qk", .{l})) |qk| try mlx.check(mlx.mlx_astype(&prod, qk, .float32, m.s)) else {
            const qw = try getW(w, "layers.{d}.engram.q_weight", .{l});
            const kw = try getW(w, "layers.{d}.engram.k_weight", .{l});
            var q32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q32);
            var k32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(k32);
            try mlx.check(mlx.mlx_astype(&q32, qw, .float32, m.s));
            try mlx.check(mlx.mlx_astype(&k32, kw, .float32, m.s));
            try mlx.check(mlx.mlx_multiply(&prod, q32, k32, m.s));
        }
        _ = try m.own(prod);
        try mlx.check(mlx.mlx_array_eval(prod));
        m.engrams[k] = .{
            .layer = l,
            .wkv = try actLin(m, w, try getLin(m, w, cols * c.dsv41_engram_head_dim, "layers.{d}.engram.wkv", .{l})),
            .qk = prod,
            .table = try engram.Table.open(m.gpa, dir, k, l, c.dsv41_engram_rows[k], c.dsv41_engram_head_dim),
        };
        if (c.dsv41_streamed) m.engrams[k].table.readDirect() else m.engrams[k].table.openCodes();
        opened += 1;
    }
}

// ── per-request state ────────────────────────────────────────────────────

/// Append-only rows on the GPU, growing by a quarter; a rollback is offset-only.
pub const Rows = struct {
    buf: A = none,
    used: usize = 0,
    cap: usize = 0,
    width: usize,
    dtype: mlx.mlx_dtype,

    fn deinit(self: *Rows) void {
        if (self.buf.ctx != null) _ = mlx.mlx_array_free(self.buf);
    }

    fn append(self: *Rows, x: A, s: S) !void {
        const n = dim(x, 0);
        if (n == 0) return;
        const end = try std.math.add(usize, self.used, n);
        if (end > self.cap) {
            const cap = try cache_codec.rowCapacity(self.cap, end);
            var z = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_zeros(&z, &[_]c_int{ ci(cap), ci(self.width) }, 2, self.dtype, s));
            if (self.used > 0) {
                const old = try self.view(self.used, s);
                defer _ = mlx.mlx_array_free(old);
                const zeros = z;
                defer _ = mlx.mlx_array_free(zeros);
                var up = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_slice_update(&up, zeros, old, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ ci(self.used), ci(self.width) }, 2, &[_]c_int{ 1, 1 }, 2, s));
                z = up;
            }
            if (self.buf.ctx != null) _ = mlx.mlx_array_free(self.buf);
            self.buf = z;
            self.cap = cap;
        }
        var xc = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(xc);
        try mlx.check(mlx.mlx_astype(&xc, x, self.dtype, s));
        var up = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_slice_update(&up, self.buf, xc, &[_]c_int{ ci(self.used), 0 }, 2, &[_]c_int{ ci(end), ci(self.width) }, 2, &[_]c_int{ 1, 1 }, 2, s));
        _ = mlx.mlx_array_free(self.buf);
        self.buf = up;
        self.used = end;
    }

    /// Rows [0, n) (caller frees).
    fn view(self: *const Rows, n: usize, s: S) !A {
        var o = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(o);
        try mlx.check(mlx.mlx_slice(&o, self.buf, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ ci(n), ci(self.width) }, 2, &[_]c_int{ 1, 1 }, 2, s));
        return o;
    }
};

/// The window's rows by absolute position in a ring of window + slack rows.
pub const Ring = struct {
    buf: A,
    cap: usize,
    width: usize,

    fn init(cap: usize, width: usize, dt: mlx.mlx_dtype, s: S) !Ring {
        var z = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(z);
        try mlx.check(mlx.mlx_zeros(&z, &[_]c_int{ ci(cap), ci(width) }, 2, dt, s));
        return .{ .buf = z, .cap = cap, .width = width };
    }

    fn deinit(self: *Ring) void {
        _ = mlx.mlx_array_free(self.buf);
    }

    /// Rows for positions [p0, p0 + n); only the last `cap` can survive.
    fn write(self: *Ring, x: A, p0: usize, s: S) !void {
        const n = dim(x, 0);
        const keep_n = @min(n, self.cap);
        const first = p0 + n - keep_n;
        var done: usize = 0;
        while (done < keep_n) {
            const slot = (first + done) % self.cap;
            const run = @min(keep_n - done, self.cap - slot);
            var part = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(part);
            try mlx.check(mlx.mlx_slice(&part, x, &[_]c_int{ ci(n - keep_n + done), 0 }, 2, &[_]c_int{ ci(n - keep_n + done + run), ci(self.width) }, 2, &[_]c_int{ 1, 1 }, 2, s));
            var cast = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cast);
            try mlx.check(mlx.mlx_astype(&cast, part, mlx.mlx_array_dtype(self.buf), s));
            var up = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice_update(&up, self.buf, cast, &[_]c_int{ ci(slot), 0 }, 2, &[_]c_int{ ci(slot + run), ci(self.width) }, 2, &[_]c_int{ 1, 1 }, 2, s));
            _ = mlx.mlx_array_free(self.buf);
            self.buf = up;
            done += run;
        }
    }

    /// Rows for positions [lo, hi) in order; `hi - lo <= cap`.
    fn read(self: *const Ring, sc: *Scope, lo: usize, hi: usize) !A {
        std.debug.assert(hi - lo <= self.cap);
        var idx: [512]i32 = undefined;
        for (lo..hi, 0..) |p, k| idx[k] = @intCast(p % self.cap);
        return sc.take(self.buf, try sc.ints(idx[0 .. hi - lo], &.{ci(hi - lo)}), 0);
    }

    /// `read(hi - len, hi)` where `hi` is a GPU int32 scalar (at least `len`): the same slots, the same take.
    fn readAt(self: *const Ring, sc: *Scope, hi: A, len: usize) !A {
        std.debug.assert(len <= self.cap);
        const pos = try sc.add(try sc.sub(hi, try sc.i(@intCast(len))), try sc.arange(0, len));
        return sc.take(self.buf, try sc.op2(mlx.mlx_remainder, pos, try sc.i(@intCast(self.cap))), 0);
    }
};

pub const LState = struct {
    win: Ring,
    comp: ?Rows = null,
    idx_k: ?Rows = null,
    /// Ratio > 1 compressors: the open group's kv and gate rows, f32.
    pend_kv: A = none,
    pend_gate: A = none,

    fn deinit(self: *LState) void {
        self.win.deinit();
        if (self.comp) |*r| r.deinit();
        if (self.idx_k) |*r| r.deinit();
        if (self.pend_kv.ctx != null) _ = mlx.mlx_array_free(self.pend_kv);
        if (self.pend_gate.ctx != null) _ = mlx.mlx_array_free(self.pend_gate);
    }
};

/// What a verify chunk needs to keep only a prefix: each pooling
/// compressor's rows from its open group's first token on, and the chunk's
/// DSpark main-hidden rows (committed only once the accepted count is known).
pub const Verify = struct {
    n0: usize,
    comp_used: []usize,
    idx_used: []usize,
    pend_kv: []A,
    pend_gate: []A,
    mh: A = none,
};

pub const State = struct {
    gpa: std.mem.Allocator,
    n: usize = 0,
    layers: []LState,
    /// The request's compressed token ids (Engram look-back).
    hist: std.ArrayList(u32) = .empty,
    /// Per DSpark stage: the main-stream KV rows of committed positions.
    ds: []Ring = &.{},
    /// The last committed position's main hidden `[1, targets * dim]`.
    mh: A = none,
    verify: ?Verify = null,
    /// One prompt boundary awaiting transfer to the engine (or the excluded configuration's legacy resume).
    snap: ?Snap = null,
    snap_at: ?usize = null,
    snap_ids: []u32 = &.{},
    snap_vision_key: u64 = 0,
    /// prompt/ced_lazy.zig: the decoder layers' window rings and the DSpark rows hold the last chunk's replay, unevaluated.
    ced_lazy: bool = false,
    /// `MLX_SERVE_DSV41_ENGRAM_KV_CACHE`: this state's id as the cache's owner (0: none yet).
    kvc_owner: u64 = 0,
    /// `MLX_SERVE_DSV41_DRAFT_VOCAB`: the draft vocabulary with this request's prompt ids added (`draftPromptVocab`).
    draft_extra: ?DraftExtra = null,
    /// A sampled request's drafts score every id, as without `MLX_SERVE_DSV41_DRAFT_VOCAB` (`draftPromptVocab`): its
    /// proposal q is then the whole row's, and a sampled round's drafts and tokens are the whole vocabulary's.
    draft_whole: bool = false,
    /// True after a `Want.encode` chunk: encoder layers `[0..ced_split)` and compressed caches are up to date at `n`,
    /// while decoder layers `[ced_split..n_layers)` window rings, `ds` and `mh` are stale until a `cedTail` pass runs.
    decoder_stale: bool = false,
    /// The request's directional ablation (`abl.stateArm`), owned: every pass over the state runs under it, the DSpark
    /// rounds the engine runs between forwards included.
    ablation: ?abl.Ablation = null,
    /// The ablation key the state's rows were computed under (`abl.variantOf`; `.none` for none); null where nothing
    /// says: a snapshot read back from the disk tier, whose entry the host keys by its variant.
    variant: ?abl.Variant = .none,

    pub fn deinit(self: *State) void {
        if (self.draft_extra) |*x| x.deinit();
        abl.stateDisarm(self);
        if (self.snap) |*sn| sn.deinit(self.gpa);
        self.gpa.free(self.snap_ids);
        for (self.layers) |*l| l.deinit();
        self.gpa.free(self.layers);
        for (self.ds) |*r| r.deinit();
        self.gpa.free(self.ds);
        self.hist.deinit(self.gpa);
        if (self.mh.ctx != null) _ = mlx.mlx_array_free(self.mh);
        self.dropVerify();
    }

    fn dropVerify(self: *State) void {
        const v = self.verify orelse return;
        for (v.pend_kv) |x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(x);
        };
        for (v.pend_gate) |x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(x);
        };
        if (v.mh.ctx != null) _ = mlx.mlx_array_free(v.mh);
        self.gpa.free(v.comp_used);
        self.gpa.free(v.idx_used);
        self.gpa.free(v.pend_kv);
        self.gpa.free(v.pend_gate);
        self.verify = null;
    }
};

fn arrayBytes(a: A) u64 {
    if (a.ctx == null) return 0;
    return @as(u64, mlx.mlx_array_size(a)) * @as(u64, mlx.mlx_array_itemsize(a));
}

/// The decode state's resident bytes: every layer's window ring, compressed and indexer rows (their
/// capacity, as allocated), open pooling group, and the DSpark windows. What `kv_cache_bytes` reports for
/// this module, whose state lives outside the KVCache.
pub fn stateBytes(st: *const State) u64 {
    var bytes: u64 = 0;
    for (st.layers) |*l| {
        bytes += arrayBytes(l.win.buf) + arrayBytes(l.pend_kv) + arrayBytes(l.pend_gate);
        if (l.comp) |r| bytes += arrayBytes(r.buf);
        if (l.idx_k) |r| bytes += arrayBytes(r.buf);
    }
    for (st.ds) |r| bytes += arrayBytes(r.buf);
    if (st.snap) |*sn| bytes += sn.bytes();
    return bytes + arrayBytes(st.mh) + abl.retainedBytes(st.ablation);
}

pub fn initState(m: *const Dsv41Model, gpa: std.mem.Allocator) !State {
    const layers = try gpa.alloc(LState, m.n_layers);
    var made: usize = 0;
    errdefer {
        for (layers[0..made]) |*l| l.deinit();
        gpa.free(layers);
    }
    const hd = m.cfg.head_dim;
    const cap = m.cfg.sliding_window + RING_SLACK;
    for (layers, 0..) |*l, li| {
        l.* = .{ .win = try Ring.init(cap, hd, m.act, m.s) };
        made += 1;
        if (m.isKvSource(li)) l.comp = .{ .width = hd, .dtype = m.act };
        if (m.isOwner(li)) l.idx_k = .{ .width = m.cfg.dsv4_index_head_dim, .dtype = m.act };
    }
    var st: State = .{ .gpa = gpa, .layers = layers };
    if (m.n_mtp > 0) {
        st.ds = try gpa.alloc(Ring, m.n_mtp);
        for (st.ds, 0..) |*r, k| r.* = Ring.init(cap, hd, m.act, m.s) catch |e| {
            for (st.ds[0..k]) |*q| q.deinit();
            gpa.free(st.ds);
            return e;
        };
    }
    return st;
}

// ── numerics ──────────────────────────────────────────────────────────────

/// The reference's activation quant round trips (`act_quant`, `fp4_act_quant`):
/// fp8 / 32 / ue8m0, fp4 / 32 / ue8m0, fp4 / 16 / e4m3 (`ROPE_TAIL_SOURCE`).
pub const Qat = enum { fp8_ue8m0, fp4_ue8m0, fp4_e4m3 };

/// Rope on the last `rd` channels of `x` `[L, D]` or `[L, H, D]`, row k at
/// position `scale * (offset + k)`, adjacent pairs, in f32, then `qk`'s round
/// trip (`ROPE_TAIL_SOURCE`); the result in `out_dt` (null: x's dtype).
/// `offset`: an int32 scalar (an input of a compiled stretch).
pub fn ropeTail(sc: *Scope, m: *const Dsv41Model, x: A, periods: A, offset: A, scale: f32) !A {
    return ropeQat(sc, m, x, periods, offset, scale, null, null);
}

pub fn ropeQat(sc: *Scope, m: *const Dsv41Model, x: A, periods: A, offset: A, scale: f32, qk: ?Qat, out_dt: ?mlx.mlx_dtype) !A {
    const n: usize = mlx.mlx_array_size(x);
    const scal = try sc.keep(mlx.mlx_array_new_data(&[_]f32{scale}, &[_]c_int{1}, 1, .float32));
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const sh = mlx.getShape(x);
    const dt = mlx.mlx_array_dtype(x);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, sh.ptr, sh.len, out_dt orelse dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(n), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, @intCast(@min(n, 256)), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "RD", @intCast(m.cfg.dsv4_rope_head_dim)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "ROW", ci(n / dim(x, 0))));
    const kind: c_int = if (m.qat_off or qk == null) 0 else @as(c_int, @backingInt(qk.?)) + 1;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "QK", kind));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "OT", out_dt orelse dt));
    const iv = mlx.mlx_vector_array_new_data(&[_]A{ x, periods, offset, scal }, 4);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, m.rope_kernel, iv, cfg, sc.s));
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
}

/// The query tail: `ropeTail`'s roped channels of `x` [L, H, D] alone, [L, H, rope dims]: the same words as
/// `ropeTail(x, periods, offset, 1.0)` there.
pub fn ropeTailOnly(sc: *Scope, m: *const Dsv41Model, x: A, periods: A, offset: A) !A {
    const L = dim(x, 0);
    const H = dim(x, 1);
    const rd: usize = @intCast(m.cfg.dsv4_rope_head_dim);
    if (lev.onUnlessZero(.PF_ROPE_PAIRS) and rd % 2 == 0 and rd > 0) return ropeTailPairs(sc, m, x, periods, offset, L, H, rd);
    const n = L * H * rd;
    const scal = try sc.keep(mlx.mlx_array_new_data(&[_]f32{1.0}, &[_]c_int{1}, 1, .float32));
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const dt = mlx.mlx_array_dtype(x);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(H), ci(rd) }, 3, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(n), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, @intCast(@min(n, 256)), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "RD", ci(rd)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HH", ci(H)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "OT", dt));
    const iv = mlx.mlx_vector_array_new_data(&[_]A{ x, periods, offset, scal }, 4);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, m.rope_tail_only_kernel, iv, cfg, sc.s));
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
}
/// `MLX_SERVE_DSV41_PF_ROPE_PAIRS`: `ropeTailOnly` a thread a (row, pair) over the row's heads
/// (kernels/rope_tail_pairs.metal): each pair's angle, cosine and sine once a row, the stock kernel's words.
fn ropeTailPairs(sc: *Scope, m: *const Dsv41Model, x: A, periods: A, offset: A, L: usize, H: usize, rd: usize) !A {
    _ = m;
    const n = L * rd / 2;
    const scal = try sc.keep(mlx.mlx_array_new_data(&[_]f32{1.0}, &[_]c_int{1}, 1, .float32));
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const dt = mlx.mlx_array_dtype(x);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(H), ci(rd) }, 3, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(n), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, @intCast(@min(n, 256)), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "RD", ci(rd)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HH", ci(H)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "OT", dt));
    const iv = mlx.mlx_vector_array_new_data(&[_]A{ x, periods, offset, scal }, 4);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    if (rope_pairs_k == null) rope_pairs_k = try buildKernel("dsv41_rope_tail_pairs", &.{ "x", "periods", "off", "scal" }, &.{"out"}, qtail.rope_tail_pairs_source, "");
    _ = rope_pairs_calls.fetchAdd(1, .monotonic);
    if (!rope_pairs_logged.swap(true, .monotonic)) log.info(lev.line(.PF_ROPE_PAIRS) ++ " (rows {d}, heads {d})\n", .{ L, H });
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, rope_pairs_k.?, iv, cfg, sc.s));
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
}
var rope_pairs_k: ?mlx.mlx_fast_metal_kernel = null;
var rope_pairs_logged = std.atomic.Value(bool).init(false);
/// Pair launches taken (tests read it).
pub var rope_pairs_calls = std.atomic.Value(usize).init(0);

pub fn ropeFor(m: *const Dsv41Model, li: usize) *const Rope {
    return if (m.ratio(li) > 0) &m.rope_yarn else &m.rope_plain;
}

pub const Split = struct { pre: A, post: A, comb: A };
pub const Normed = struct { sp: Split, h: A };

/// `hcSplit` of `x` plus the rms-normed collapse of `x` with `cpre` (the
/// previous mix: the staggered hyper-connections). A decode-width block is one
/// stage (`hcStage`), a wide one the mix and norm kernels.
pub fn hcPreNorm(sc: *Scope, m: *const Dsv41Model, x: A, cpre: A, hc: *const Hc, norm_w: A) !Normed {
    const n: Normed = if (dim(x, 0) <= region_rows) blk: {
        const r = try hcStage(sc, m, x, null, cpre, hc, norm_w);
        break :blk .{ .sp = r.sp, .h = r.h };
    } else try hcPreNormWide(sc, m, x, cpre, hc, norm_w);
    return n;
}

/// `hcPreNorm` for blocks of many rows, where throughput rules: the mix and norm kernels.
pub fn hcPreNormWide(sc: *Scope, m: *const Dsv41Model, x: A, cpre: A, hc: *const Hc, norm_w: A) !Normed {
    const eps = try hcEps(sc, m);
    return hcNorm(sc, m, try hcMixWide(sc, m, x, hc, eps), x, cpre, norm_w, eps);
}
/// `hcPreNormWide`'s mix kernel: `x`'s mix logits `[L, mix]` f32, which `hcNorm` turns into the split.
pub fn hcMixWide(sc: *Scope, m: *const Dsv41Model, x: A, hc: *const Hc, eps: A) !A {
    const L = dim(x, 0);
    const mix = dim(hc.fn_w, 0);
    const tg = m.hc_tg;
    const cols = for (hc_mix_cols) |c| {
        if (mix % c == 0) break c;
    } else unreachable;
    var zv = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(zv);
    {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(mix) }, 2, .float32));
        const rows = hc_mix_rows;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(mix / cols * tg), ci((L + rows - 1) / rows), 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(tg), 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TG", ci(tg)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "R", ci(rows)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "M", ci(cols)));
        const iv = mlx.mlx_vector_array_new_data(&[_]A{ x, hc.fn_w, hc.scale, hc.base, eps }, 5);
        defer _ = mlx.mlx_vector_array_free(iv);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&zv, m.hc_mix_kernel, iv, cfg, sc.s));
    }
    var z = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&z, zv, 0), &z);
}

/// Metal caps a register-heavy kernel's threadgroup below 1024 on some GPUs (M1/M2): launches every hc kernel once at
/// `m.hc_tg` threads and halves it until they run.
fn probeHcThreads(gpa: std.mem.Allocator, m: *Dsv41Model) !void {
    while (true) {
        probeHcOnce(gpa, m) catch |e| {
            if (e != error.MlxError or m.hc_tg <= 32 or !mlx.takeErrorIf("Thread group size")) return e;
            m.hc_tg /= 2;
            log.info("[dsv41] hc kernels: {d} threads per threadgroup on this GPU\n", .{m.hc_tg});
            continue;
        };
        return;
    }
}

/// `m.topk_tg` threads, halved until the GPU runs them (M1/M2 grant the kernel fewer than 1024).
fn probeTopkThreads(gpa: std.mem.Allocator, m: *Dsv41Model) !void {
    if (!mlx.streamIsGpu(m.s)) return;
    while (true) {
        probeTopkOnce(gpa, m) catch |e| {
            if (e != error.MlxError or m.topk_tg <= 32 or !mlx.takeErrorIf("Thread group size")) return e;
            m.topk_tg /= 2;
            log.info("[dsv41] top-k kernel: {d} threads per threadgroup on this GPU\n", .{m.topk_tg});
            continue;
        };
        return;
    }
}

fn probeTopkOnce(gpa: std.mem.Allocator, m: *const Dsv41Model) !void {
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    try evalAll(&.{try topkRows(&sc, m, try sc.zeros(&.{ 1, 64 }, .float32), 8)});
}

fn probeHcOnce(gpa: std.mem.Allocator, m: *const Dsv41Model) !void {
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    const D = ci(m.cfg.hidden_size);
    const nh = ci(m.cfg.dsv4_hc_mult);
    const mix = (2 + nh) * nh;
    const x = try sc.zeros(&.{ 1, nh, D }, m.act);
    const y = try sc.zeros(&.{ 1, D }, m.act);
    const w = try sc.zeros(&.{D}, m.act);
    const cpre = try sc.zeros(&.{ 1, nh }, .float32);
    const hc: Hc = .{ .fn_w = try sc.zeros(&.{ mix, nh * D }, .float32), .scale = try sc.zeros(&.{mix}, .float32), .base = try sc.zeros(&.{mix}, .float32) };
    const sp: Split = .{ .pre = none, .post = try sc.zeros(&.{ 1, nh }, .float32), .comb = try sc.zeros(&.{ 1, nh, nh }, .float32) };
    const wide = try hcPreNormWide(&sc, m, x, cpre, &hc, w);
    const plain = try hcStage(&sc, m, x, null, cpre, &hc, w);
    const expand = try hcStage(&sc, m, x, .{ .y = y, .sp = &sp }, cpre, &hc, w);
    try evalAll(&.{ wide.h, wide.sp.comb, plain.h, plain.sp.comb, expand.h, expand.x1, expand.sp.comb });
}

pub fn hcEps(sc: *Scope, m: *const Dsv41Model) !A {
    return sc.keep(mlx.mlx_array_new_data(&[_]f32{ m.cfg.rms_norm_eps, m.cfg.dsv4_hc_eps }, &[_]c_int{2}, 1, .float32));
}

/// `in_region`: `x1` is the published x1 region (the region within its cap).
pub const Staged = struct { x1: A, sp: Split, h: A, z: A = none, in_region: bool = false };
pub const Expand = struct { y: A, sp: *const Split };

/// `hcPreNorm` (with `ex`: `hcExpandPreNorm`, the stream being `hcExpand(x, y, ex.sp)`) as
/// `HC_STAGE_SOURCE` and `HC_SPLIT_SOURCE`.
pub fn hcStage(sc: *Scope, m: *const Dsv41Model, x: A, ex: ?Expand, cpre: A, hc: *const Hc, norm_w: A) !Staged {
    const tg = m.hc_tg;
    const L = dim(x, 0);
    const D = dim(x, 2);
    const nh = m.cfg.dsv4_hc_mult;
    const mix = dim(hc.fn_w, 0);
    const dt = mlx.mlx_array_dtype(x);
    if (mix != (2 + nh) * nh) return error.Dsv41HcStage;
    const eps = try hcEps(sc, m);
    var outs: [3]A = undefined; // h_out, z, x1
    {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(D) }, 2, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(mix) }, 2, .float32));
        if (ex != null) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, mlx.getShape(x).ptr, 3, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci((mix + 1) * tg), ci(L), 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(tg), 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TG", ci(tg)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HC", ci(nh)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "ND", ci((D + tg - 1) / tg)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
        const iv = if (ex) |e|
            mlx.mlx_vector_array_new_data(&[_]A{ x, try sc.astype(e.y, dt), e.sp.post, e.sp.comb, cpre, norm_w, hc.fn_w, hc.scale, hc.base, eps }, 10)
        else
            mlx.mlx_vector_array_new_data(&[_]A{ x, cpre, norm_w, hc.fn_w, hc.scale, hc.base, eps }, 7);
        defer _ = mlx.mlx_vector_array_free(iv);
        var ov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, if (ex != null) m.hc_stage_x_kernel else m.hc_stage_kernel, iv, cfg, sc.s));
        for (outs[0..if (ex != null) 3 else 2], 0..) |*o, k| {
            o.* = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_vector_array_get(o, ov, k));
            _ = try sc.keep(o.*);
        }
    }
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(nh) }, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(nh) }, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(nh), ci(nh) }, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32, ci(L), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HC", ci(nh)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "ITERS", @intCast(m.cfg.dsv4_hc_sinkhorn_iters)));
    const iv = mlx.mlx_vector_array_new_data(&[_]A{ outs[1], eps }, 2);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, m.hc_split_kernel, iv, cfg, sc.s));
    var g: [3]A = undefined;
    for (&g, 0..) |*o, k| {
        o.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(o, ov, k));
        _ = try sc.keep(o.*);
    }
    return .{ .x1 = if (ex != null) outs[2] else x, .sp = .{ .pre = g[0], .post = g[1], .comb = g[2] }, .h = outs[0], .z = outs[1] };
}

/// `hcPreNorm` for the stream `hcExpand(x, y, sp)` makes, which it returns beside the rest. At decode
/// width the expand is rebuilt wherever the stage reads it, saving its dispatch from the chain; a wide
/// block pays for that rebuild in every mix, so it expands once.
pub fn hcExpandPreNorm(sc: *Scope, m: *const Dsv41Model, x: A, y: A, sp: *const Split, cpre: A, hc: *const Hc, norm_w: A) !Staged {
    const s: Staged = if (dim(x, 0) <= region_rows) try hcStage(sc, m, x, .{ .y = y, .sp = sp }, cpre, hc, norm_w) else blk: {
        if (try hcExpandNormFresh(sc, m, x, y, sp, cpre, hc, norm_w)) |f| break :blk f;
        const x1 = try hcExpand(sc, x, y, sp);
        const r = try hcPreNormWide(sc, m, x1, cpre, hc, norm_w);
        break :blk .{ .x1 = x1, .sp = r.sp, .h = r.h };
    };
    return s;
}
/// scratch_x1.zig: rows from which a wide layer's streams after its attention go into the prompt's x1 region.
const scratch_rows = 4096;
/// scratch_x1.zig: `hcExpandPreNorm` of a wide layer whose streams `x1` are written into the prompt's x1
/// region (`hcExpandScratch`), the norms reading its published alias.
fn hcExpandPreNormScratch(sc: *Scope, m: *const Dsv41Model, x: A, y: A, sp: *const Split, cpre: A, hc: *const Hc, norm_w: A) !Staged {
    // hc_fuse.zig (unless refused at load): the expand and the FFN-side norm in one launch into the region (in
    // place when `x` is the region), then the mixes over it; the layer's tail may then write in place over the region,
    // as below.
    if (hcf_k != null) if (try hcExpandNormScratch(sc, m, x, y, sp, cpre, hc, norm_w)) |s| {
        return s;
    };
    // A region the regions' cap leaves no room for: the fresh array, as `hcExpandPreNorm`.
    const got = try hcExpandScratch(sc, x, y, sp);
    const x1 = if (got) |v| v else try hcExpand(sc, x, y, sp);
    const r = try hcPreNormWide(sc, m, x1, cpre, hc, norm_w);
    // The layer's tail may write in place over the region (`moeExpand`'s `into`).
    return .{ .x1 = x1, .sp = r.sp, .h = r.h, .in_region = got != null };
}
/// scratch_x1.zig: `hcExpand` with its words written into the prompt's x1 region (glm5's expand into it, behind the
/// region's last reader), returned as the region's published alias (its readers ordered after the write by MLX's fence
/// on the writer's pass); null when the regions' cap leaves no room for it.
fn hcExpandScratch(sc: *Scope, x: A, y: A, sp: *const Split) !?A {
    const L = dim(x, 0);
    const dt = mlx.mlx_array_dtype(x);
    const region = (try sx1.ps().x1.ensure(mlx.getShape(x), dt)) orelse return null;
    const x4 = try sc.reshape(x, &.{ 1, ci(L), ci(dim(x, 1)), ci(dim(x, 2)) });
    // glm5's expand reads `y` in the streams' dtype (its own cast, as `hcExpand` hands it).
    const y4 = try sc.astype(try sc.expand(y, 0), dt);
    try sx1.ps().x1.wrote(try sc.keep(try sx1.expandInto(sc.s, y4, x4, sp.post, sp.comb, region, sx1.ps().x1.after(x4))));
    return try sc.keep(try sx1.ps().x1.publish(sc.s));
}

/// The hc split of the mixes `z` and the collapse of `x` with `cpre`, rms-normed.
pub fn hcNorm(sc: *Scope, m: *const Dsv41Model, z: A, x: A, cpre: A, norm_w: A, eps: A) !Normed {
    const L = dim(x, 0);
    const D = dim(x, 2);
    const nh = m.cfg.dsv4_hc_mult;
    const tg = m.hc_tg;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(nh) }, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(nh) }, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(nh), ci(nh) }, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(D) }, 2, mlx.mlx_array_dtype(x)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(tg), ci(L), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(tg), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TG", ci(tg)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HC", ci(nh)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "ITERS", @intCast(m.cfg.dsv4_hc_sinkhorn_iters)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", mlx.mlx_array_dtype(x)));
    const iv = mlx.mlx_vector_array_new_data(&[_]A{ z, x, cpre, norm_w, eps }, 5);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, m.hc_norm_kernel, iv, cfg, sc.s));
    var outs: [4]A = undefined;
    for (&outs, 0..) |*o, k| {
        o.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(o, ov, k));
        _ = try sc.keep(o.*);
    }
    return .{ .sp = .{ .pre = outs[0], .post = outs[1], .comb = outs[2] }, .h = outs[3] };
}
// ── hc_fuse.zig ──────────────────────────────────────────────────────────────────────────────
/// The fused hc launches, built and probed at load; null: refused on this GPU (or not the GPU stream).
const HcFuse = struct { mix_norm: mlx.mlx_fast_metal_kernel, exp_norm: mlx.mlx_fast_metal_kernel, exp_norm_into: mlx.mlx_fast_metal_kernel };
var hcf_k: ?HcFuse = null;
/// hc_fuse.zig: the fused launches built, and run once at `m.hc_tg` threads: a GPU that grants one fewer
/// threads (the stock kernels' reduction order then out of reach) refuses them by name, the stock kernels serving.
pub fn hcFuseInit(gpa: std.mem.Allocator, m: *Dsv41Model) !void {
    if (hcf_k != null) return;
    if (!mlx.streamIsGpu(m.s)) {
        log.info("[dsv41] the fused hc kernels need the GPU stream: the stock hc kernels serve\n", .{});
        return;
    }
    const mix_norm = try buildKernel("dsv41_hc_mix_norm", &.{ "x", "fn", "scale", "base", "eps", "cpre", "w", "w2" }, &.{ "z", "h_out", "h2" }, hcf.mix_norm_source, "");
    errdefer _ = mlx.mlx_fast_metal_kernel_free(mix_norm);
    const exp_norm = try buildKernel("dsv41_hc_expand_norm", &.{ "y", "res", "post", "comb", "cpre", "w", "eps" }, &.{ "h_out", "x1" }, hcf.expand_norm_source, hcf.expand_norm_fresh_header);
    errdefer _ = mlx.mlx_fast_metal_kernel_free(exp_norm);
    const exp_norm_into = try buildKernel("dsv41_hc_expand_norm_into", &.{ "y", "res", "post", "comb", "cpre", "w", "eps", "dst", "after" }, &.{ "h_out", "carrier" }, hcf.expand_norm_source, hcf.expand_norm_into_header);
    errdefer _ = mlx.mlx_fast_metal_kernel_free(exp_norm_into);
    hcf_k = .{ .mix_norm = mix_norm, .exp_norm = exp_norm, .exp_norm_into = exp_norm_into };
    errdefer hcf_k = null;
    probeHcFuse(gpa, m) catch |e| {
        if (e != error.MlxError or !mlx.takeErrorIf("Thread group size")) return e;
        log.err("[dsv41] the fused hc kernels refused: a fused hc kernel does not run at {d} threads a threadgroup (the stock hc kernels' count) on this GPU; the stock hc kernels serve\n", .{m.hc_tg});
        _ = mlx.mlx_fast_metal_kernel_free(mix_norm);
        _ = mlx.mlx_fast_metal_kernel_free(exp_norm);
        _ = mlx.mlx_fast_metal_kernel_free(exp_norm_into);
        hcf_k = null;
        return;
    };
    log.info("[dsv41] the fused hc kernels run at {d} threads a threadgroup\n", .{m.hc_tg});
}
fn probeHcFuse(gpa: std.mem.Allocator, m: *const Dsv41Model) !void {
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    const D = ci(m.cfg.hidden_size);
    const nh = ci(m.cfg.dsv4_hc_mult);
    const mix = (2 + nh) * nh;
    const x = try sc.zeros(&.{ 1, nh, D }, m.act);
    const y = try sc.zeros(&.{ 1, D }, m.act);
    const w = try sc.zeros(&.{D}, m.act);
    const cpre = try sc.zeros(&.{ 1, nh }, .float32);
    const hc: Hc = .{ .fn_w = try sc.zeros(&.{ mix, nh * D }, .float32), .scale = try sc.zeros(&.{mix}, .float32), .base = try sc.zeros(&.{mix}, .float32) };
    const sp: Split = .{ .pre = none, .post = try sc.zeros(&.{ 1, nh }, .float32), .comb = try sc.zeros(&.{ 1, nh, nh }, .float32) };
    const eps = try hcEps(&sc, m);
    const a = try hcMixNormFused(&sc, m, x, cpre, &hc, w, w, eps);
    const f = try hcExpandNormLaunch(&sc, m, x, y, &sp, cpre, w, eps, null, none);
    const g = try hcExpandNormLaunch(&sc, m, x, y, &sp, cpre, w, eps, try sc.zeros(&.{ 1, nh, D }, m.act), x);
    try evalAll(&.{ a.z, a.n.h, a.h2, a.n.sp.comb, f.h, f.x1, g.h, g.carrier });
}
/// The hc split of the mixes `z` (`HC_SPLIT_SOURCE`, hc_norm's split statements): pre, post and comb of every row.
fn hcSplitWide(sc: *Scope, m: *const Dsv41Model, z: A, eps: A) !Split {
    const L = dim(z, 0);
    const nh = m.cfg.dsv4_hc_mult;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(nh) }, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(nh) }, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(nh), ci(nh) }, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32, ci(L), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HC", ci(nh)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "ITERS", @intCast(m.cfg.dsv4_hc_sinkhorn_iters)));
    const iv = mlx.mlx_vector_array_new_data(&[_]A{ z, eps }, 2);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, m.hc_split_kernel, iv, cfg, sc.s));
    var g: [3]A = undefined;
    for (&g, 0..) |*o, k| {
        o.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(o, ov, k));
        _ = try sc.keep(o.*);
    }
    return .{ .pre = g[0], .post = g[1], .comb = g[2] };
}
const MixNorm = struct { n: Normed, h2: A, z: A };
/// hc_fuse.zig: `hcMixWide` of `x` and `hcNorm` of its mixes (with `w2`, `hcNorm` again under `w2`: `.h2`)
/// as one launch (`kernels/hc_mix_norm.metal`), then the split from the mixes: the same words.
pub fn hcMixNormFused(sc: *Scope, m: *const Dsv41Model, x: A, cpre: A, hc: *const Hc, norm_w: A, w2: ?A, eps: A) !MixNorm {
    const k = (hcf_k orelse return error.Dsv41HcFuseOff).mix_norm;
    const L = dim(x, 0);
    const D = dim(x, 2);
    const nh = m.cfg.dsv4_hc_mult;
    const mix = dim(hc.fn_w, 0);
    const tg = m.hc_tg;
    const cols = for (hc_mix_cols) |c| {
        if (mix % c == 0) break c;
    } else unreachable;
    const dt = mlx.mlx_array_dtype(x);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(mix) }, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(D) }, 2, dt));
    if (w2 != null) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(D) }, 2, dt)) else try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{1}, 1, dt));
    const rows = hc_mix_rows;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci((mix / cols + 1) * tg), ci((L + rows - 1) / rows), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(tg), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TG", ci(tg)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "R", ci(rows)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "M", ci(cols)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HC", ci(nh)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "H2", @intFromBool(w2 != null)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    const iv = mlx.mlx_vector_array_new_data(&[_]A{ x, hc.fn_w, hc.scale, hc.base, eps, cpre, norm_w, w2 orelse norm_w }, 8);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, sc.s));
    var outs: [3]A = undefined;
    for (&outs, 0..) |*o, i| {
        o.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(o, ov, i));
        _ = try sc.keep(o.*);
    }
    const sp = try hcSplitWide(sc, m, outs[0], eps);
    return .{ .n = .{ .sp = sp, .h = outs[1] }, .h2 = if (w2 != null) outs[2] else none, .z = outs[0] };
}
const ExpandNorm = struct { x1: A, h: A, carrier: A };
/// hc_fuse.zig: the hc expand of `x` by `y` and `sp` and its collapse with `cpre` rms-normed by `norm_w` as
/// one launch (`kernels/hc_expand_norm.metal`): the new stream into `dst` behind `after` (`.carrier`, the write's
/// one-word output; `dst` may be `x`'s own buffer), else a fresh `.x1`; `.h` the normed rows. The same words as the
/// expand and `hcNorm`.
pub fn hcExpandNormLaunch(sc: *Scope, m: *const Dsv41Model, x: A, y: A, sp: *const Split, cpre: A, norm_w: A, eps: A, dst: ?A, after: A) !ExpandNorm {
    const ks = hcf_k orelse return error.Dsv41HcFuseOff;
    const L = dim(x, 0);
    const nh = dim(x, 1);
    const D = dim(x, 2);
    const dt = mlx.mlx_array_dtype(x);
    const tg = m.hc_tg;
    // The expand reads `y` in the stream's dtype (`hcExpandScratch`'s cast).
    const yt = try sc.astype(y, dt);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(D) }, 2, dt));
    if (dst != null) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{1}, 1, .uint32)) else try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(nh), ci(D) }, 3, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(tg), ci(L), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(tg), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TG", ci(tg)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HC", ci(nh)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    const ins_fresh = [_]A{ yt, x, sp.post, sp.comb, cpre, norm_w, eps };
    const ins_into = [_]A{ yt, x, sp.post, sp.comb, cpre, norm_w, eps, dst orelse none, after };
    const iv = if (dst != null) mlx.mlx_vector_array_new_data(&ins_into, ins_into.len) else mlx.mlx_vector_array_new_data(&ins_fresh, ins_fresh.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, if (dst != null) ks.exp_norm_into else ks.exp_norm, iv, cfg, sc.s));
    var outs: [2]A = undefined;
    for (&outs, 0..) |*o, i| {
        o.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(o, ov, i));
        _ = try sc.keep(o.*);
    }
    return if (dst != null) .{ .x1 = none, .h = outs[0], .carrier = outs[1] } else .{ .x1 = outs[1], .h = outs[0], .carrier = none };
}
/// The attention side's hc of a wide layer (`hcPreNormWide`; with `w2` also RA_FUSED's read-ahead norm, `.hp`):
/// one launch (`hcMixNormFused`, unless hc_fuse.zig's kernels were refused at load).
pub fn attnHcWide(sc: *Scope, m: *const Dsv41Model, x: A, pres: A, ly: *const Layer, w2: ?A) !struct { pa: Normed, hp: A } {
    const eps = try hcEps(sc, m);
    if (hcf_k != null) {
        const r = try hcMixNormFused(sc, m, x, pres, &ly.hc_attn, ly.attn_norm, w2, eps);
        return .{ .pa = r.n, .hp = r.h2 };
    }
    const z = try hcMixWide(sc, m, x, &ly.hc_attn, eps);
    const pa = try hcNorm(sc, m, z, x, pres, ly.attn_norm, eps);
    const hp = if (w2) |w| (try hcNorm(sc, m, z, x, pres, w, eps)).h else none;
    return .{ .pa = pa, .hp = hp };
}
/// hc_fuse.zig: `hcExpandPreNormScratch`'s expand and norm as one launch into the x1 region, then the
/// mixes over the published region and the split from them; null when the regions' cap leaves no room.
fn hcExpandNormScratch(sc: *Scope, m: *const Dsv41Model, x: A, y: A, sp: *const Split, cpre: A, hc: *const Hc, norm_w: A) !?Staged {
    const region = (try sx1.ps().x1.ensure(mlx.getShape(x), mlx.mlx_array_dtype(x))) orelse return null;
    const eps = try hcEps(sc, m);
    const f = try hcExpandNormLaunch(sc, m, x, y, sp, cpre, norm_w, eps, region, sx1.ps().x1.after(x));
    try sx1.ps().x1.wrote(f.carrier);
    const x1 = try sc.keep(try sx1.ps().x1.publish(sc.s));
    const z = try hcMixWide(sc, m, x1, hc, eps);
    // The layer's tail may write in place over the region (`moeExpand`'s `into`), as the stock path's.
    return .{ .x1 = x1, .sp = try hcSplitWide(sc, m, z, eps), .h = f.h, .in_region = true };
}

/// hc_fuse.zig: `hcExpandPreNorm`'s expand and norm as one launch into a fresh stream, then the mixes over it and the
/// split from them, the stock launches' words (`MLX_SERVE_DSV41_HC_EXPAND_NORM`); null where that is off or the fused
/// kernels were refused at load.
pub fn hcExpandNormFresh(sc: *Scope, m: *const Dsv41Model, x: A, y: A, sp: *const Split, cpre: A, hc: *const Hc, norm_w: A) !?Staged {
    if (hcf_k == null or !lev.onUnlessZero(.HC_EXPAND_NORM)) return null;
    if (!hc_expand_norm_logged.swap(true, .monotonic)) log.info(lev.line(.HC_EXPAND_NORM) ++ " (rows {d})\n", .{dim(x, 0)});
    const eps = try hcEps(sc, m);
    const f = try hcExpandNormLaunch(sc, m, x, y, sp, cpre, norm_w, eps, null, none);
    return .{ .x1 = f.x1, .sp = try hcSplitWide(sc, m, try hcMixWide(sc, m, f.x1, hc, eps), eps), .h = f.h };
}

/// Collapse the hc copies `[L, hc, D]` with `pre` `[L, hc]`, in f32.
pub fn hcCollapse(sc: *Scope, x: A, pre: A) !A {
    const w = try sc.expand(pre, 1); // [L, 1, hc]
    const y = try sc.matmul(w, try sc.astype(x, .float32)); // [L, 1, D]
    return sc.astype(try sc.reshape(y, &.{ ci(dim(x, 0)), ci(dim(x, 2)) }), mlx.mlx_array_dtype(x));
}

/// The logits `[L, vocab]` f32 of the final hidden rows `h` [L, dim]: the head over the final norm, a verify's
/// (`verify`) each as its plain step's one row, or under a vocabulary split this rank's part gathered with every other
/// rank's (every rank gathers, so the split goes first). A rank that holds no head has `h` stand in.
pub fn headLogits(sc: *Scope, m: *const Dsv41Model, h: A, verify: bool) !A {
    const eps = m.cfg.rms_norm_eps;
    if (m.head_part) |*p| {
        const gather = clusterHooks().tp_gather orelse return error.DsvTpNotJoined;
        const part = try vocabPart(sc, p, try sc.rms(h, m.norm, eps));
        return sc.astype(try vocabJoin(sc, try sc.keep(try gather(part)), p.size, m.vocab), .float32);
    }
    if (!m.hasHead()) return sc.astype(h, .float32);
    if (dim(h, 0) > 1 and kernelAt(m, .head, dim(h, 0), verify) == .one_row) return headRows(sc, m, h);
    return sc.astype(try m.head.apply(sc, try sc.rms(h, m.norm, eps)), .float32);
}

/// The f32 logits of each final hidden row `h` [L, dim] on its own, as a plain step's one row (`Exact.head`).
fn headRows(sc: *Scope, m: *const Dsv41Model, h: A) !A {
    const L = dim(h, 0);
    var ys: [dkern.max_rows]A = undefined;
    if (L > ys.len) return error.Dsv41ExactWidth;
    for (0..L) |l| ys[l] = try sc.rms(try sc.slice(h, 0, l, l + 1), m.norm, m.cfg.rms_norm_eps);
    // The head over all the rows on the one-row kernel; else each row's head alone.
    if (try rowQmv(sc, &m.head, try sc.concat(ys[0..L], 0))) |lg| return sc.astype(lg, .float32);
    for (ys[0..L]) |*y| y.* = try sc.astype(try m.head.apply(sc, y.*), .float32);
    return sc.concat(ys[0..L], 0);
}

/// `out[k] = post[k] * y + sum_j comb[j, k] * x[j]` — the new stream.
pub fn hcExpand(sc: *Scope, x: A, y: A, sp: *const Split) !A {
    const L = dim(x, 0);
    const x4 = try sc.reshape(x, &.{ 1, ci(L), ci(dim(x, 1)), ci(dim(x, 2)) });
    const c: glm5.Collapsed = .{ .x = none, .post = sp.post, .comb = sp.comb };
    const o = try sc.keep(try glm5.expand(sc.s, try sc.expand(y, 0), x4, &c));
    return sc.reshape(o, mlx.getShape(x));
}

/// The SDK's clamped SwiGLU in f32; a limit of 0 or below clamps nothing.
pub fn clampedSwiglu(sc: *Scope, gate: A, up: A, limit: f32) !A {
    const g = try sc.astype(gate, .float32);
    const u_ = try sc.astype(up, .float32);
    if (limit > 0) return sc.keep(try clampedSwiGLU(sc.s, g, u_, limit));
    return sc.mul(try sc.mul(g, try sc.sigmoid(g)), u_);
}

// ── attention ──────────────────────────────────────────────────────────────

/// What attention layers hand down within one span of one chunk.
pub const Shared = struct {
    topk: A = none, // [L, k] compressed indices, -1 = none
    cand: A = none, // [L, n_blocks] candidate blocks
    img: A = none, // [L] bool: the rows inside an image span (`Spans.img` for this span)
    /// A replay tail's first position: the window band stops there, the decode-width graphs are skipped and no
    /// compressor runs (the split layer's read the whole chunk).
    floor: ?usize = null,
    /// Set by `attention` when it handed back the heads grouped and inverse-roped (`attnGather`'s `grouped`).
    grouped: bool = false,
    /// set by `wideLayer` when it ran the layer's compressor for every span before the span
    /// loop; `attention` then runs none and reads its own causal prefix of the caches.
    compressed: bool = false,
    /// A replaying chunk's last decoder layer on its last span: nothing but the chunk's logits reads its output rows,
    /// so its MoE routes the last row only (`moeLast`).
    last_row: bool = false,
    /// MLX_SERVE_DSV41_PF_IDX_PASS: this span's rows of the indexer's queries and head weights, made once over the
    /// pass by `wideLayer`; `compressed` then scores them (`indexerQ`) instead of projecting the span itself.
    idx_q: A = none,
    idx_w: A = none,
};

/// `x` normed attention input `[L, dim]` at positions [p0, p0 + L). With `pre` (the rows' projections,
/// made over the whole chunk by `wideLayer`) the heads `[L, H, hd]` come back before `attnOut`.
pub fn attention(sc: *Scope, m: *Dsv41Model, st: *State, li: usize, x: A, p0: usize, sh: *Shared, pre: ?Proj) !A {
    const c = &m.cfg;
    const ly = &m.layers[li];
    const L = dim(x, 0);
    const hd = c.head_dim;
    const ls = &st.layers[li];
    const pos = try sc.i(ci(p0));
    const compiled = pre == null and sh.floor == null and compiledAt(m, L);

    var pj: Proj = undefined;
    if (pre) |p| pj = p else if (compiled) {
        var a: [3]A = undefined;
        try runRegion(sc, m, li, .q_kv, &.{ x, pos }, &a);
        pj = .{ .q = a[0], .kv = a[1], .qr = a[2] };
    } else pj = try qkvProj(sc, m, ly, ropeFor(m, li).fwd, x, pos);
    var q = pj.q;
    const qr = pj.qr;
    const kv = pj.kv;

    const window = c.sliding_window;
    var keys_w = none;
    var wp: usize = 0;
    if (compiled) try ls.win.write(kv, p0, sc.s) else {
        const prev_lo = @max(sh.floor orelse 0, if (p0 + 1 > window) p0 + 1 - window else 0);
        const prev = if (p0 > prev_lo) try ls.win.read(sc, prev_lo, p0) else none;
        wp = p0 - prev_lo;
        keys_w = if (prev.ctx != null) try sc.concat(&.{ prev, kv }, 0) else kv;
        try ls.win.write(kv, p0, sc.s);
    }

    const comp_rows, const topk = try compressed(sc, m, st, li, x, qr, p0, sh);

    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    if (compiled) {
        const o = try attnDecode(sc, m, ly, q, ls.win, comp_rows, topk, p0, scale, ropeFor(m, li).inv);
        var y: [1]A = undefined;
        try runRegion(sc, m, li, .attn_out, &.{o}, &y);
        return if (m.tp != null) tpSum(sc, m, y[0]) else y[0];
    }
    const K = if (comp_rows.ctx != null) dim(topk, 1) else 0;
    const core = try attnCore(m, sc.s, q, keys_w, comp_rows, K);
    _ = core_calls[@intFromEnum(core)].fetchAdd(1, .monotonic);
    // The flash kernel stores its heads grouped and inverse-roped only, so a call outside a wide layer takes them so too
    // and skips attnOut's rope; a wide layer's run region only where the wide layer opened one.
    const grouped = core == .flash or (core == .gather and pre != null);
    const gr: ?Grouped = if (grouped) .{ .periods = ropeFor(m, li).inv, .p0 = p0, .region = pre != null } else null;
    // The heads unroped (`qt` set): a core other than the gather and flash reads the whole roped heads.
    if ((core == .f16 or core == .f32) and pj.qt.ctx != null) q = try ropeTail(sc, m, q, ropeFor(m, li).fwd, pos, 1.0);
    const o = switch (core) {
        .gather, .flash => try attnGatherRun(sc, m, core, ly.sink, q, pj.qt, keys_w, wp, comp_rows, topk, scale, gr),
        .f16 => try attnWide(sc, m, ly.sink, q, keys_w, wp, comp_rows, topk, scale, m.act),
        .f32 => try attnWideF32(sc, ly.sink, q, keys_w, try windowBand(sc, wp, L, window), comp_rows, topk, scale, m.act),
    };
    if (m.trace) |t| {
        try t.put("sa_q_{d}", .{li}, q);
        try t.put("sa_kv_{d}", .{li}, keys_w);
        try t.put("sa_o_{d}", .{li}, o);
    }

    if (pre != null) {
        sh.grouped = grouped;
        return o;
    }
    const y = if (grouped) try ly.wo_b.apply(sc, try attnOutA(sc, m, ly, o, null)) else try attnOut(sc, m, ly, ropeFor(m, li).inv, o, pos);
    return if (m.tp != null) tpSum(sc, m, y) else y;
}

/// A prompt-attention call's core (`attnCore`).
pub const Core = enum { gather, flash, f16, f32 };

/// Each core's prompt-attention calls served in this process (the served-route tests' meter).
pub var core_calls: [4]std.atomic.Value(usize) = @splat(.init(0));
/// The route tests' planted control: the old fall-through, without the flash kernel (which served only a wide layer):
/// the gather at picks in tiles of 64, else the f16 core wherever it fits.
pub var core_plant = false;

/// MLX_SERVE_DSV41_ATTN_F16 at load: the f16 core may serve without NAX unless =0; on NAX only when named on.
pub fn attnF16At(raw: ?[*:0]const u8, nax: bool) bool {
    return if (raw == null) !nax else env.onValue(raw);
}

/// The one owner of a prompt-attention call's core (every call past `attnDecode`), from its shape, dtypes, device and
/// the load's switches alone, never from its caller. On NAX: the flash kernel where it is on and takes the call (64
/// heads, window plus picks within 1,024), else the gather (picks in tiles of 64), else the f32 chain; the f16 core
/// only where ATTN_F16 is named on. Without NAX: the f16 core where the call fits its 1,024-column softmax, else (or
/// under ATTN_F16=0) the f32 chain. FLASH_ATTN=1 refuses by name a call the flash kernel cannot take.
pub fn attnCore(m: *const Dsv41Model, s: mlx.mlx_stream, q: A, keys_w: A, comp_rows: A, K: usize) error{FlashAttnShape}!Core {
    const H = dim(q, 1);
    const D = dim(q, 2);
    const W = m.cfg.sliding_window;
    const gpu = mlx.streamIsGpu(s);
    const f16_ok = (m.act == .bfloat16 or m.act == .float16) and dim(keys_w, 0) + K <= ATTN_SOFTMAX_MAX_COLS and gpu;
    const g = m.attn_gather orelse return if (m.attn_f16 and f16_ok) .f16 else .f32;
    const og = m.cfg.dsv4_o_groups;
    const bf = mlx.mlx_array_dtype(q) == .bfloat16 and mlx.mlx_array_dtype(keys_w) == .bfloat16 and (K == 0 or mlx.mlx_array_dtype(comp_rows) == .bfloat16);
    const shape = gpu and bf and gatherShape(W, H, D, K) and og > 0 and H % og == 0;
    if (core_plant) return if (shape and K % 64 == 0) .gather else if (f16_ok) .f16 else .f32;
    // A trace records the plain heads, which the flash kernel does not store.
    const flash = shape and g.flash != null and m.trace == null and D == 512 and m.cfg.dsv4_rope_head_dim == 64 and H % (16 * @as(usize, @intCast(fa.hgn))) == 0;
    if (fa.ps().explicit and g.flash != null and !flash) return error.FlashAttnShape;
    if (flash) return .flash;
    if (shape and K % 64 == 0) return .gather;
    return if (m.attn_f16 and f16_ok) .f16 else .f32;
}

/// The compressed rows the rows at [p0, p0 + L) attend and the indexer's picks among them (none at ratio 0): the
/// compressor and the indexer run first.
fn compressed(sc: *Scope, m: *Dsv41Model, st: *State, li: usize, x: A, qr: A, p0: usize, sh: *Shared) ![2]A {
    const ly = &m.layers[li];
    if (ly.ratio == 0) return .{ none, none };
    const clen = (p0 + dim(x, 0)) / ly.ratio;
    if (ly.comp) |*cw| if (sh.floor == null and !sh.compressed) try compress(sc, m, st, li, cw, x, p0);
    if (ly.idx) |*iw| sh.topk = if (clen == 0) none else if (sh.idx_q.ctx != null) try indexerQ(sc, m, st, li, sh.idx_w, sh.idx_q, p0, sh) else try indexer(sc, m, st, li, iw, x, qr, p0, sh);
    if (clen == 0 or sh.topk.ctx == null) return .{ none, sh.topk };
    return .{ try sc.keep(try st.layers[m.latest(li, Dsv41Model.isKvSource)].comp.?.view(clen, sc.s)), sh.topk };
}

/// A batch's state at decode width: its rows' projections `pj` (made over the whole batch) at [p0, p0 + L), its heads
/// `[L, H, hd]` back inverse-roped for the batch's one `attnOutRoped`.
fn attentionHeads(sc: *Scope, m: *Dsv41Model, st: *State, li: usize, x: A, p0: usize, sh: *Shared, pj: Proj) !A {
    const ls = &st.layers[li];
    try ls.win.write(pj.kv, p0, sc.s);
    const comp_rows, const topk = try compressed(sc, m, st, li, x, pj.qr, p0, sh);
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(m.cfg.head_dim)));
    return attnDecode(sc, m, &m.layers[li], pj.q, ls.win, comp_rows, topk, p0, scale, ropeFor(m, li).inv);
}

/// The shapes `attnGather` takes: `H` heads of `D`, a window of `W` and `K` compressed picks; the flash kernel any `K`.
fn gatherShape(W: usize, H: usize, D: usize, K: usize) bool {
    return H == 64 and D % 128 == 0 and W % 64 == 0 and W + K <= 32 * 32;
}
/// `gatherShape` for the gather's own launches (qk, sm, pv), which take `K` in tiles of 64.
fn gatherServes(W: usize, H: usize, D: usize, K: usize) bool {
    return gatherShape(W, H, D, K) and K % 64 == 0;
}

/// The compressed picks a span ending at position `end` reads where its layer's index source compresses at `ratio`
/// (0: no compressed rows): the indexer keeps `topk` of the groups that end by then (`indexerQ`'s `nb`).
fn picksAt(ratio: usize, topk: usize, end: usize) usize {
    return if (ratio == 0) 0 else @min(topk, end / ratio);
}

/// Whether every span of a run (`run` spans of `span` rows from position `start`) takes the gather, so each writes its
/// heads into the run's region: a span the gather declines hands its heads back plain, and its rows of the region
/// would hold an earlier run's. A run that does not keeps the join.
fn runGathers(c: *const Config, ratio: usize, start: usize, span: usize, run: usize) bool {
    const og = c.dsv4_o_groups;
    if (og == 0 or c.num_attention_heads % og != 0) return false;
    for (1..run + 1) |i| if (!gatherServes(c.sliding_window, c.num_attention_heads, c.head_dim, picksAt(ratio, c.dsv4_index_topk, start + i * span))) return false;
    return true;
}

/// `attnGather`'s heads as `attnOut`'s grouped projection reads them: inverse-roped with `periods` at `p0` on, laid out
/// [o_groups, L, H / o_groups * D]; `region`: a wide layer's call, which may take its run region or ring slot.
pub const Grouped = struct { periods: A, p0: usize, region: bool = false };

/// One line the first time a wide prompt span runs on the flash kernel (`MLX_SERVE_DSV41_FLASH_ATTN`).
var flash_logged = std.atomic.Value(bool).init(false);

/// `attnGatherRun` where `attnCore` picks the gather or the flash kernel, else null (the f16 core or the f32 chain).
pub fn attnGather(sc: *Scope, m: *const Dsv41Model, sink: A, q: A, qt: A, keys_w: A, wp: usize, comp_rows: A, topk: A, scale: f32, grouped: ?Grouped) !?A {
    const K = if (comp_rows.ctx != null) dim(topk, 1) else 0;
    const core = try attnCore(m, sc.s, q, keys_w, comp_rows, K);
    if (core != .gather and core != .flash) return null;
    if (core == .flash and grouped == null) return error.FlashNeedsGrouped;
    return try attnGatherRun(sc, m, core, sink, q, qt, keys_w, wp, comp_rows, topk, scale, grouped);
}

/// The wide core on the matrix units `core` (`attnCore`'s gather or flash pick, which this runs as given): each row's
/// scores against its own window and selected rows, read in place, never gathered.
/// The heads `[L, H, D]`, or with `grouped` (the flash kernel always) already inverse-roped and grouped.
/// `qt` (q_tail.zig): the heads' roped last 64 channels, `q` the unroped heads.
pub fn attnGatherRun(sc: *Scope, m: *const Dsv41Model, core: Core, sink: A, q: A, qt: A, keys_w: A, wp: usize, comp_rows: A, topk: A, scale: f32, grouped: ?Grouped) !A {
    const g = m.attn_gather orelse return error.GatherAbsent;
    const L = dim(q, 0);
    const H = dim(q, 1);
    const D = dim(q, 2);
    const W = m.cfg.sliding_window;
    const K = if (comp_rows.ctx != null) dim(topk, 1) else 0;
    const NK = W + K;
    const og = m.cfg.dsv4_o_groups;
    const p0: usize = if (grouped) |gr| gr.p0 else 0;
    const meta = try sc.ints(&.{ @intCast(wp), @intCast(W), @intCast(dim(keys_w, 0)), @intCast(K), @intCast(H), @intCast(D), @intCast(p0), @intCast(L), @intCast(og) }, &.{9});
    const picks = if (K > 0) try sc.astype(topk, .int32) else meta;
    const comp = if (K > 0) comp_rows else keys_w;
    const hs: c_int = @intCast(H / 4);
    const run = struct {
        fn one(s: *Scope, k: mlx.mlx_fast_metal_kernel, ins: []const A, shape: []const c_int, dt: mlx.mlx_dtype, grid: [2]c_int, ints: []const Tmpl, types: []const struct { [*:0]const u8, mlx.mlx_dtype }, three: bool) !A {
            const cfg = mlx.mlx_fast_metal_kernel_config_new();
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, shape.ptr, shape.len, dt));
            // attn_core.zig: `three`, (32, 1, 4) over (x / 4, rows, 4) threads, the same threadgroups.
            const ln = acore.launch(grid, three);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ln.grid[0], ln.grid[1], ln.grid[2]));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ln.tg[0], ln.tg[1], ln.tg[2]));
            for (ints) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, t.name, t.v));
            for (types) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, t[0], t[1]));
            const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
            defer _ = mlx.mlx_vector_array_free(iv);
            var ov = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(ov);
            try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, s.s));
            var o = mlx.mlx_array_new();
            return s.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
        }
    }.one;
    // MLX_SERVE_DSV41_FLASH_ATTN (flash_attn.zig): the span as one flash kernel (keys in blocks of 128, an online
    // softmax; the scores and probabilities never leave a threadgroup), its heads into the run region where a wide
    // layer's run takes one (no S or P, so no ring order: every span's carrier gates the run's publish), else grouped.
    if (core == .flash) {
        const fk = g.flash orelse return error.FlashAbsent;
        const fg = grouped orelse return error.FlashNeedsGrouped;
        if (!flash_logged.swap(true, .monotonic)) {
            log.info(lev.line(.FLASH_ATTN) ++ ": a wide prompt span on the flash kernel\n", .{});
            if (fa.ps().trim) log.info(lev.line(.FLASH_TRIM) ++ "\n", .{});
            if (fa.ps().psum) log.info(lev.line(.FLASH_PSUM) ++ "\n", .{});
        }
        const f_qt = if (qt.ctx != null) qt else q;
        const f_scal = try sc.keep(mlx.mlx_array_new_data(&[_]f32{scale}, &[_]c_int{1}, 1, .float32));
        const f_ins = [_]A{ q, keys_w, comp, picks, meta, f_qt, sink, f_scal, fg.periods };
        const f_osh = [_]c_int{ ci(og), ci(L), ci(H / og * D) };
        if (fg.region) if (g.flash_heads) |fkh| if (sat.headsTarget()) |r_hb| {
            const f_hoff = try sc.keep(mlx.mlx_array_new_data(&[_]u32{ 0, r_hb.row }, &[_]c_int{2}, 1, .uint32));
            var f_c: [1]A = .{none};
            try flashLaunch(sc, fkh, &(f_ins ++ [_]A{ sat.noDep(), f_hoff, r_hb.region, r_hb.dep2 }), &.{.{ .shape = &.{1}, .dt = .uint32 }}, L, H, qt.ctx != null, m.act, &f_c);
            try sat.headsWroteFree(f_c[0]);
            return f_c[0];
        };
        var f_o: [1]A = .{none};
        try flashLaunch(sc, fk, &f_ins, &.{.{ .shape = &f_osh, .dt = m.act }}, L, H, qt.ctx != null, m.act, &f_o);
        return f_o[0];
    }
    if (K % 64 != 0) return error.GatherPicks;
    // scratch_attn.zig: a wide span's scores and probabilities in the ring's slot j, each launch its stock text's
    // twin (qk writes s into S's slot, sm reads it and writes p into P's, pv reads p; each binds the one before's
    // carrier, and qk the carrier of the slot's last pv).
    const ring_slot: ?u1 = if (grouped) |gr| (if (gr.region) sat.take(L, H, NK) else null) else null;
    if (ring_slot) |j| {
        var r_carrier: [2]A = .{ none, none };
        const r_k = &g.ring;
        const r_off = sat.soff(j);
        const r_one: []const c_int = &.{1};
        const r_scal = try sc.keep(mlx.mlx_array_new_data(&[_]f32{scale}, &[_]c_int{1}, 1, .float32));
        const r_rd: c_int = @intCast(m.cfg.dsv4_rope_head_dim);
        const r_qk_t = [_]A{ q, keys_w, comp, picks, meta, qt, sat.ps().s_region.arr, sat.depFor(j), r_off };
        const r_qk = [_]A{ q, keys_w, comp, picks, meta, sat.ps().s_region.arr, sat.depFor(j), r_off };
        const r_ins: []const A = if (qt.ctx != null) &r_qk_t else &r_qk;
        try runKernel(sc, if (qt.ctx != null) r_k.qk_t else r_k.qk, r_ins, &.{.{ .shape = r_one, .dt = .uint32 }}, .{ ci(NK / 64 * 128), ci(L) }, &.{.{ .name = "HS", .v = hs }}, &.{.{ "T", .bfloat16 }}, r_carrier[0..1], true);
        try runKernel(sc, r_k.sm, &.{ sat.ps().s_region.arr, picks, sink, meta, r_scal, sat.ps().p_region.arr, r_carrier[0], r_off }, &.{.{ .shape = r_one, .dt = .uint32 }}, .{ ci(H * 32), ci(L) }, &.{.{ .name = "NJ", .v = ci((NK + 31) / 32) }}, &.{.{ "PT", .float16 }}, r_carrier[1..2], false);
        // The span's grouped heads straight into its run's region at its rows (`[rows, og, in]`, its `wo_a` reading the
        // region): its carrier stands for the heads (the run is joined from the region, never from them).
        if (sat.headsTarget()) |r_hb| {
            const r_hoff = try sc.keep(mlx.mlx_array_new_data(&[_]u32{ sat.slotWord(j), r_hb.row }, &[_]c_int{2}, 1, .uint32));
            var r_hc: [1]A = .{none};
            try runKernel(sc, r_k.pv_heads, &.{ sat.ps().p_region.arr, keys_w, comp, picks, meta, grouped.?.periods, r_carrier[1], r_hoff, r_hb.region, r_hb.dep2 }, &.{.{ .shape = r_one, .dt = .uint32 }}, .{ ci(D / 64 * 128), ci(L) }, &.{ .{ .name = "HS", .v = hs }, .{ .name = "GROUPED", .v = 1 }, .{ .name = "RD", .v = r_rd } }, &.{ .{ "T", .bfloat16 }, .{ "PT", .float16 }, .{ "OT", m.act } }, &r_hc, true);
            try sat.headsWrote(j, r_hc[0]);
            try sat.readBy(j, r_hc[0]);
            return r_hc[0];
        }
        var r_pv: [2]A = .{ none, none };
        try runKernel(sc, r_k.pv, &.{ sat.ps().p_region.arr, keys_w, comp, picks, meta, grouped.?.periods, r_carrier[1], r_off }, &.{ .{ .shape = &.{ ci(og), ci(L), ci(H / og * D) }, .dt = m.act }, .{ .shape = r_one, .dt = .uint32 } }, .{ ci(D / 64 * 128), ci(L) }, &.{ .{ .name = "HS", .v = hs }, .{ .name = "GROUPED", .v = 1 }, .{ .name = "RD", .v = r_rd } }, &.{ .{ "T", .bfloat16 }, .{ "PT", .float16 }, .{ "OT", m.act } }, &r_pv, true);
        try sat.readBy(j, r_pv[1]);
        return r_pv[0];
    }
    const s = if (qt.ctx != null)
        try run(sc, g.qk_t, &.{ q, keys_w, comp, picks, meta, qt }, &.{ ci(L), ci(H), ci(NK) }, .float32, .{ ci(NK / 64 * 128), ci(L) }, &.{.{ .name = "HS", .v = hs }}, &.{.{ "T", .bfloat16 }}, true)
    else
        try run(sc, g.qk, &.{ q, keys_w, comp, picks, meta }, &.{ ci(L), ci(H), ci(NK) }, .float32, .{ ci(NK / 64 * 128), ci(L) }, &.{.{ .name = "HS", .v = hs }}, &.{.{ "T", .bfloat16 }}, true);
    const scal = try sc.keep(mlx.mlx_array_new_data(&[_]f32{scale}, &[_]c_int{1}, 1, .float32));
    const p = try run(sc, g.sm, &.{ s, picks, sink, meta, scal }, &.{ ci(L), ci(H), ci(NK) }, .float16, .{ ci(H * 32), ci(L) }, &.{.{ .name = "NJ", .v = ci((NK + 31) / 32) }}, &.{.{ "PT", .float16 }}, false);
    const periods = if (grouped) |gr| gr.periods else scal;
    const shape: []const c_int = if (grouped != null) &.{ ci(og), ci(L), ci(H / og * D) } else &.{ ci(L), ci(H), ci(D) };
    const rd: c_int = @intCast(m.cfg.dsv4_rope_head_dim);
    const o = try run(sc, g.pv, &.{ p, keys_w, comp, picks, meta, periods }, shape, m.act, .{ ci(D / 64 * 128), ci(L) }, &.{ .{ .name = "HS", .v = hs }, .{ .name = "GROUPED", .v = @intFromBool(grouped != null) }, .{ .name = "RD", .v = rd } }, &.{ .{ "T", .bfloat16 }, .{ "PT", .float16 }, .{ "OT", m.act } }, true);
    return o;
}
/// scratch_attn.zig: one launch of `k` with outputs `outs` (shape, dtype), each kept in the scope and written to
/// `got` (as many as `outs`); `three`, attn_core.zig's (32, 1, 4) launch over the same threadgroups.
pub const KOut = struct { shape: []const c_int, dt: mlx.mlx_dtype };
const KType = struct { [*:0]const u8, mlx.mlx_dtype };
fn runKernel(sc: *Scope, k: mlx.mlx_fast_metal_kernel, ins: []const A, outs: []const KOut, grid: [2]c_int, ints: []const Tmpl, types: []const KType, got: []A, three: bool) !void {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    for (outs) |o| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, o.shape.ptr, o.shape.len, o.dt));
    const ln = acore.launch(grid, three);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ln.grid[0], ln.grid[1], ln.grid[2]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ln.tg[0], ln.tg[1], ln.tg[2]));
    for (ints) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, t.name, t.v));
    for (types) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, t[0], t[1]));
    const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, sc.s));
    for (got, 0..) |*x, i| {
        var o = mlx.mlx_array_new();
        x.* = try sc.res(mlx.mlx_vector_array_get(&o, ov, i), &o);
    }
}
/// MLX_SERVE_DSV41_FLASH_ATTN: one launch of the flash kernel `k` (or its heads twin) over `L` rows of `H` heads:
/// threadgroups of (32, 1, 4 hgn), H / (16 hgn) of them a row; outputs `outs`, each kept in the scope and written to `got`.
pub fn flashLaunch(sc: *Scope, k: mlx.mlx_fast_metal_kernel, ins: []const A, outs: []const KOut, L: usize, H: usize, qt_on: bool, ot: mlx.mlx_dtype, got: []A) !void {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    for (outs) |o| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, o.shape.ptr, o.shape.len, o.dt));
    const tg: c_int = 4 * fa.hgn;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32 * @divExact(ci(H), 16 * fa.hgn), ci(L), tg));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 1, tg));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HGN", fa.hgn));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "QT", @intFromBool(qt_on)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "RD", 64));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "OT", ot));
    const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, sc.s));
    for (got, 0..) |*x, i| {
        var o = mlx.mlx_array_new();
        x.* = try sc.res(mlx.mlx_vector_array_get(&o, ov, i), &o);
    }
}
/// MLX_SERVE_DSV41_PF_COMP_BF16 / MLX_SERVE_DSV41_PF_ROUTER_BF16 on at load: their gate_gemm bf16 instantiations
/// compiled now, not on a first prompt (each a fresh Metal compile of MLX's NAX GEMM headers, about a second): one
/// launch over 64 and one over 65 rows of zeros (both row alignments), at the first compressor's and router's weights.
fn warmGateGemmBf16(m: *Dsv41Model) !void {
    const comp = lev.onUnlessZero(.PF_COMP_BF16);
    const router = lev.onUnlessZero(.PF_ROUTER_BF16);
    if ((!comp and !router) or !device.naxAvailable() or !mlx.streamIsGpu(m.s)) return;
    var sc = Scope.init(m.gpa, m.s);
    defer sc.deinit();
    var ys: [4]A = @splat(none);
    var n: usize = 0;
    const W = struct { w: A, sum: ggemm.Sum };
    var ws: [2]?W = .{ null, null };
    if (comp) for (m.layers[0..m.n_layers]) |*ly| if (ly.ratio > 1) if (ly.comp) |*cw| if (cw.wgate == null and cw.wkv.ext == null and cw.wkv.s.ctx == null and cw.wkv.w.ctx != null) {
        ws[0] = .{ .w = cw.wkv.w, .sum = .blocked };
        break;
    };
    if (router) for (m.layers[0..m.n_layers]) |*ly| if (ly.gate_w.ctx != null) {
        ws[1] = .{ .w = ly.gate_w, .sum = .single };
        break;
    };
    for (ws) |o| if (o) |wv| for ([_]c_int{ 64, 65 }) |rows| {
        const x = try sc.zeros(&.{ rows, ci(dim(wv.w, 1)) }, .bfloat16);
        if (try ggemm.bf16F32(sc.s, x, wv.w, true, wv.sum)) |y| {
            ys[n] = try sc.keep(y);
            n += 1;
        }
    };
    if (n == 0) return;
    try evalAll(ys[0..n]);
    log.info("deepseek_v41: gate_gemm's bf16 launches (PF_COMP_BF16 {}, PF_ROUTER_BF16 {}) compiled at load\n", .{ comp, router });
}

/// scratch_attn.zig: each ring twin compiled at load by one launch over a one-row span of zeros (both qk
/// twins: Q_TAIL's and the plain one), evaluated; the regions it made then let go.
fn warmRing(m: *Dsv41Model) !void {
    var sc = Scope.init(m.gpa, m.s);
    defer sc.deinit();
    defer sat.releaseAll();
    const c = &m.cfg;
    const H: usize = c.num_attention_heads;
    const D: usize = c.head_dim;
    const W: usize = c.sliding_window;
    const ring = try sat.layerBegin(mlx.streamIsGpu(m.s), 1, H, W);
    if (!ring and (fa.ps().mode != .on or !mlx.streamIsGpu(m.s))) return;
    defer if (ring) sat.layerEnd();
    const q = try sc.zeros(&.{ 1, ci(H), ci(D) }, .bfloat16);
    const qt = try sc.zeros(&.{ 1, ci(H), 64 }, .bfloat16);
    const kw = try sc.zeros(&.{ ci(W), ci(D) }, .bfloat16);
    const sink = try sc.zeros(&.{ 1, ci(H), 1 }, .float32);
    const periods = try sc.ones(&.{ci(c.dsv4_rope_head_dim / 2)}, .float32);
    var heads: [2]A = undefined;
    for (&heads, 0..) |*h, i| h.* = (try attnGather(&sc, m, sink, q, if (i == 0) qt else none, kw, W - 1, none, none, 1.0, .{ .periods = periods, .p0 = 0, .region = true })) orelse return;
    try evalAll(&heads);
    // MLX_SERVE_DSV41_FLASH_ATTN on: the flash kernel's heads-region twin compiled at load too, by the same spans into a
    // one-row run region (the served layers' full runs launch it; a first prompt compiles nothing).
    const og: usize = c.dsv4_o_groups;
    if (fa.ps().mode == .on and og > 0 and try sat.headsLayerBegin(true, 1, og, H / og * D, m.act)) {
        defer sat.headsLayerEnd();
        sat.headsSpan(true, true, 0);
        var carriers: [2]A = undefined;
        for (&carriers, 0..) |*h, i| h.* = (try attnGather(&sc, m, sink, q, if (i == 0) qt else none, kw, W - 1, none, none, 1.0, .{ .periods = periods, .p0 = 0, .region = true })) orelse return;
        try evalAll(&carriers);
        log.info("deepseek_v41: the flash kernel ({s}) and its heads-region twin compiled at load, both query-tail texts\n", .{flashName()});
    } else if (fa.ps().mode == .on) log.info("deepseek_v41: the flash kernel ({s}) compiled at load, both query-tail texts; no heads regions\n", .{flashName()});
}

/// The flash kernel's switch as the log names it.
fn flashName() []const u8 {
    return if (fa.ps().trim and fa.ps().psum) "MLX_SERVE_DSV41_FLASH_TRIM + MLX_SERVE_DSV41_FLASH_PSUM" else if (fa.ps().trim) "MLX_SERVE_DSV41_FLASH_TRIM" else if (fa.ps().psum) "MLX_SERVE_DSV41_FLASH_PSUM" else "MLX_SERVE_DSV41_FLASH_ATTN";
}

/// `[L, wp + L]`: query i sees the window rows (wp + i - window, wp + i].
pub fn windowBand(sc: *Scope, wp: usize, L: usize, window: usize) !A {
    const qpos = try sc.reshape(try sc.arange(wp, wp + L), &.{ ci(L), 1 });
    const kpos = try sc.reshape(try sc.arange(0, wp + L), &.{ 1, ci(wp + L) });
    return sc.op2(mlx.mlx_logical_and, try sc.op2(mlx.mlx_less_equal, kpos, qpos), try sc.op2(mlx.mlx_greater, kpos, try sc.sub(qpos, try sc.i(@intCast(window)))));
}

/// A span's scores, softmax and weighted rows as the f32 op chain: the window
/// band `band` [L, Wk], then the selected compressed rows (`topk` < 0 = none);
/// the per-head sink joins the softmax denominator only.
pub fn attnWideF32(sc: *Scope, sink: A, q: A, keys_w: A, band: A, comp_rows: A, topk: A, scale: f32, out_dt: mlx.mlx_dtype) !A {
    const qf = try sc.astype(q, .float32);
    const kw = try sc.astype(keys_w, .float32);
    var logits = try sc.matmul(qf, try sc.t2(kw)); // [L, H, Wk]
    var mask = try sc.expand(band, 1);
    var g = none;
    if (comp_rows.ctx != null) {
        const safe = try sc.op2(mlx.mlx_maximum, topk, try sc.i(0));
        g = try sc.astype(try sc.take(comp_rows, safe, 0), .float32); // [L, k, hd]
        const lc = try sc.matmul(qf, try sc.transpose(g, &.{ 0, 2, 1 })); // [L, H, k]
        logits = try sc.concat(&.{ logits, lc }, -1);
        mask = try sc.concat(&.{ mask, try sc.expand(try sc.op2(mlx.mlx_greater_equal, topk, try sc.i(0)), 1) }, -1);
    }
    logits = try sc.where(mask, try sc.mul(logits, try sc.f(scale)), try sc.f(-std.math.inf(f32)));
    const mx = try sc.op2(mlx.mlx_maximum, try sc.max(logits, -1, true), sink);
    const p = try sc.op1(mlx.mlx_exp, try sc.sub(logits, mx));
    const denom = try sc.add(try sc.sum(p, -1, true), try sc.op1(mlx.mlx_exp, try sc.sub(sink, mx)));
    const wk = dim(keys_w, 0);
    var o = try sc.matmul(try sc.slice(p, -1, 0, wk), kw);
    if (g.ctx != null) o = try sc.add(o, try sc.matmul(try sc.slice(p, -1, wk, dim(p, -1)), g));
    return sc.astype(try sc.div(o, denom), out_dt); // [L, H, hd]
}

/// `attnWideF32` with f16 GEMMs and one softmax kernel (`ATTN_SOFTMAX_SOURCE`) that finishes the scale in f32 and writes
/// normalized f16 probabilities, so no sum leaves f16's range. Operands convert to f16 exactly (fp8/fp4 codes times
/// power-of-two scales) and the keys are rms-normed, so nothing nears f16's maximum.
pub fn attnWide(sc: *Scope, m: *const Dsv41Model, sink: A, q: A, keys_w: A, wp: usize, comp_rows: A, topk: A, scale: f32, out_dt: mlx.mlx_dtype) !A {
    const L = dim(q, 0);
    const H = dim(q, 1);
    const D = dim(q, 2);
    const Wk = dim(keys_w, 0);
    const K = if (comp_rows.ctx != null) dim(topk, 1) else 0;
    const h16 = mlx.mlx_dtype.float16;
    // q carries the power of two under `scale` (exact), so the raw f16 scores sit within 2x of the
    // logits and overflow only where the logits would; the kernel applies the rest in f32.
    const pow2 = @exp2(@floor(@log2(scale)));
    const qh = try sc.astype(try sc.mul(q, try sc.astype(try sc.f(pow2), mlx.mlx_array_dtype(q))), h16);
    const kw = try sc.astype(keys_w, h16);
    const lw = try sc.matmul(try sc.reshape(qh, &.{ ci(L * H), ci(D) }), try sc.t2(kw)); // [L*H, Wk]
    var g = none;
    var lc = lw;
    var picks = none;
    if (K > 0) {
        picks = try sc.astype(topk, .int32);
        const safe = try sc.op2(mlx.mlx_maximum, picks, try sc.i(0));
        g = try sc.take(try sc.astype(comp_rows, h16), safe, 0); // [L, K, D]
        lc = try sc.matmul(qh, try sc.transpose(g, &.{ 0, 2, 1 })); // [L, H, K]
    }
    const meta_v = [_]i32{ @intCast(wp), @intCast(m.cfg.sliding_window), @intCast(Wk), @intCast(K) };
    const meta = try sc.ints(&meta_v, &.{meta_v.len});
    const scal = try sc.keep(mlx.mlx_array_new_data(&[_]f32{scale / pow2}, &[_]c_int{1}, 1, .float32));
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L * H), ci(Wk) }, 2, h16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(if (K > 0) L else 1), ci(if (K > 0) H else 1), ci(@max(K, 1)) }, 3, h16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(H * 32), ci(L), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(@min(H * 32, 128)), 1, 1));
    // NJ rounded to a multiple of 4: a handful of kernel variants per process, not one per span width.
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NJ", ci((Wk + K + 127) / 128 * 4)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "OT", h16));
    const inputs = [_]A{ lw, lc, if (K > 0) picks else meta, sink, meta, scal };
    const iv = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, m.attn_softmax_kernel, iv, cfg, sc.s));
    var pw = mlx.mlx_array_new();
    _ = try sc.res(mlx.mlx_vector_array_get(&pw, ov, 0), &pw);
    var pc = mlx.mlx_array_new();
    _ = try sc.res(mlx.mlx_vector_array_get(&pc, ov, 1), &pc);
    var o = try sc.reshape(try sc.matmul(pw, kw), &.{ ci(L), ci(H), ci(D) });
    if (K > 0) o = try sc.add(o, try sc.matmul(pc, g));
    return sc.astype(o, out_dt);
}

/// Whether `indexScores` will take `indexScoresNax` for `(m, s, q, keys)`.
pub fn useIndexNax(m: *const Dsv41Model, s: mlx.mlx_stream, q: A, keys: A) bool {
    const dt = mlx.mlx_array_dtype(keys);
    return m.idx_nax_kernel != null and mlx.streamIsGpu(s) and dim(q, 0) > region_rows and dim(keys, 0) > 0 and (dt == .bfloat16 or dt == .float16) and dim(q, 1) > 0 and dim(q, 1) <= 128 and dim(q, 2) % 16 == 0 and dim(q, 2) <= 128;
}

/// The indexer's scores `[L, nb]` (`IDX_SCORE_SOURCE`): a decode block keeps the scalar kernel's bits,
/// a wide block takes the multi-row NAX matrix kernel where available and eligible, else `idx_tile`.
pub fn indexScores(sc: *Scope, m: *const Dsv41Model, q: A, keys: A, weights: A, wscale: f32, p0: usize, ratio: usize) !A {
    const L = dim(q, 0);
    const nb = dim(keys, 0);
    const ih = dim(q, 1);
    const ihd = dim(q, 2);
    const wide = L > region_rows and nb > 0 and ih % 8 == 0 and ih <= 128 and ihd % 8 == 0;
    // `MLX_SERVE_DSV41_PF_IDX_NAX` (prompt/idx_nax.zig) first where it serves, then the matmul2d scorer, then idx_tile.
    if (wide) if (try idx_nax.scores(sc, q, keys, weights, wscale, p0, ratio)) |v| return v;
    if (useIndexNax(m, sc.s, q, keys))
        return indexScoresNax(sc, m, q, keys, weights, wscale, p0, ratio);
    if (wide) return indexScoresTiled(sc, m, q, keys, weights, wscale, p0, ratio);
    return indexScoresScalar(sc, m, q, keys, weights, wscale, p0, ratio);
}

/// Tile and dispatch geometry for `IDX_NAX_SOURCE`.
pub fn idxNaxGeom(L: usize, nb: usize, ihd: usize) struct { bm: usize, bn: usize, tgn: usize, dk: usize, gx: usize, gy: usize } {
    const bm: usize = if (L <= 16) 16 else 32;
    const bn: usize = 32;
    const tgn: usize = (bm / 16) * (bn / 32) * 32;
    const dk: usize = if (ihd % 64 == 0) 64 else if (ihd % 32 == 0) 32 else 16;
    return .{ .bm = bm, .bn = bn, .tgn = tgn, .dk = dk, .gx = (L + bm - 1) / bm * tgn, .gy = (nb + bn - 1) / bn };
}

pub fn indexScoresNax(sc: *Scope, m: *const Dsv41Model, q: A, keys: A, weights: A, wscale: f32, p0: usize, ratio: usize) !A {
    const L = dim(q, 0);
    const nb = dim(keys, 0);
    const ihd = dim(q, 2);
    const dt = mlx.mlx_array_dtype(keys);
    const geom = idxNaxGeom(L, nb, ihd);
    const meta = try sc.ints(&.{ @intCast(p0), @intCast(ratio) }, &.{2});
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(nb) }, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(geom.gx), ci(geom.gy), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(geom.tgn), 1, 1));
    inline for (.{ .{ "IH", dim(q, 1) }, .{ "IHD", ihd }, .{ "BM", geom.bm }, .{ "BN", geom.bn }, .{ "DK", geom.dk } }) |kv| {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, kv[0], ci(kv[1])));
    }
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    const q_in = if (mlx.mlx_array_dtype(q) == dt) q else try sc.astype(q, dt);
    const inputs = [_]A{ q_in, keys, weights, meta, try sc.keep(mlx.mlx_array_new_data(&[_]f32{wscale}, &[_]c_int{1}, 1, .float32)) };
    const iv = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, m.idx_nax_kernel.?, iv, cfg, sc.s));
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
}

pub fn indexScoresTiled(sc: *Scope, m: *const Dsv41Model, q: A, keys: A, weights: A, wscale: f32, p0: usize, ratio: usize) !A {
    const L = dim(q, 0);
    const nb = dim(keys, 0);
    const dt = mlx.mlx_array_dtype(keys);
    const kt: usize = if (dt == .float32) 32 else 64; // the staged tile stays at 16 KB
    const meta = try sc.ints(&.{ @intCast(p0), @intCast(ratio) }, &.{2});
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(nb) }, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci((nb + kt - 1) / kt * 128), ci(L), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "IH", ci(dim(q, 1))));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "IHD", ci(dim(q, 2))));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "KT", ci(kt)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    const inputs = [_]A{ try sc.astype(q, dt), keys, weights, meta, try sc.keep(mlx.mlx_array_new_data(&[_]f32{wscale}, &[_]c_int{1}, 1, .float32)) };
    const iv = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, m.idx_tile_kernel, iv, cfg, sc.s));
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
}

pub fn indexScoresScalar(sc: *Scope, m: *const Dsv41Model, q: A, keys: A, weights: A, wscale: f32, p0: usize, ratio: usize) !A {
    const L = dim(q, 0);
    const nb = dim(keys, 0);
    const meta = try sc.ints(&.{ @intCast(p0), @intCast(ratio) }, &.{2});
    const tg: usize = 256;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(nb) }, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci((nb + tg - 1) / tg * tg), ci(L), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(tg), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "IH", ci(dim(q, 1))));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "IHD", ci(dim(q, 2))));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "KT", mlx.mlx_array_dtype(keys)));
    const inputs = [_]A{ q, keys, weights, meta, try sc.keep(mlx.mlx_array_new_data(&[_]f32{wscale}, &[_]c_int{1}, 1, .float32)) };
    const iv = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, m.idx_score_kernel, iv, cfg, sc.s));
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
}

/// `attention`'s scores, softmax and weighted rows for a decode block as one
/// kernel (`ATTN_DEC_SOURCE`); the ring already holds this step's rows. With
/// `inv`, the heads leave inverse-roped (`attnOut`'s first step).
pub fn attnDecode(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, q: A, win: Ring, comp_rows: A, topk: A, p0: usize, scale: f32, inv: ?A) !A {
    if (m.dec.attn) |k| if (try dkern.attn.partials(sc, k, m, q, win, comp_rows, topk, p0, scale)) |p|
        return attnMerge(sc, m, ly, .{ p.acc, p.m, p.l }, p.splits, try attnMeta(sc, m, q, win, comp_rows, topk, p0), inv);
    const K = if (comp_rows.ctx != null) dim(topk, 1) else 0;
    return attnDecodeSplit(sc, m, ly, q, win, comp_rows, topk, p0, scale, attnSplits(m.cfg.sliding_window + K), inv);
}

pub fn attnDecodeSplit(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, q: A, win: Ring, comp_rows: A, topk: A, p0: usize, scale: f32, splits: c_int, inv: ?A) !A {
    const rd: c_int = if (inv != null) @intCast(m.cfg.dsv4_rope_head_dim) else 0;
    const periods = inv orelse try sc.zeros(&.{1}, .float32);
    const L = dim(q, 0);
    const H = dim(q, 1);
    const D = dim(q, 2);
    const K = if (comp_rows.ctx != null) dim(topk, 1) else 0;
    const meta = try attnMeta(sc, m, q, win, comp_rows, topk, p0);
    const scal = try sc.keep(mlx.mlx_array_new_data(&[_]f32{scale}, &[_]c_int{1}, 1, .float32));
    const comp = if (K > 0) try sc.astype(comp_rows, mlx.mlx_array_dtype(win.buf)) else win.buf;
    const ids = if (K > 0) try sc.astype(topk, .int32) else meta;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    if (splits == 1) {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(H), ci(D) }, 3, m.act));
    } else {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(H), splits, ci(D) }, 4, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(H), splits }, 3, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(H), splits }, 3, .float32));
    }
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(H * ATTN_DEC_NSG * 32), ci(L), splits));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ATTN_DEC_NSG * 32, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "D", ci(D)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NSG", ATTN_DEC_NSG));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "S", splits));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "KT", mlx.mlx_array_dtype(win.buf)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "OT", m.act));
    if (splits == 1) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "RD", rd));
    const inputs = [_]A{ q, win.buf, comp, ids, ly.sink, meta, scal, periods };
    const iv = mlx.mlx_vector_array_new_data(&inputs, if (splits == 1) inputs.len else inputs.len - 1);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, if (splits == 1) m.attn_dec_kernel else m.attn_split_kernel, iv, cfg, sc.s));
    if (splits == 1) {
        var o = mlx.mlx_array_new();
        return sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
    }
    var parts: [3]A = undefined;
    for (&parts, 0..) |*x, k| {
        x.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(x, ov, k));
        _ = try sc.keep(x.*);
    }
    return attnMerge(sc, m, ly, parts, splits, meta, inv);
}

/// The decode attention kernels' meta: {p0, L, K, window, cap, n_comp}.
fn attnMeta(sc: *Scope, m: *const Dsv41Model, q: A, win: Ring, comp_rows: A, topk: A, p0: usize) !A {
    const K = if (comp_rows.ctx != null) dim(topk, 1) else 0;
    const meta_v = [_]i32{ @intCast(p0), @intCast(dim(q, 0)), @intCast(K), @intCast(m.cfg.sliding_window), @intCast(win.cap), if (K > 0) @intCast(dim(comp_rows, 0)) else 0 };
    return sc.ints(&meta_v, &.{meta_v.len});
}

/// The `splits` partials (weighted rows, maxes, sums) of each (row, head) merged with the sink (`ATTN_MERGE_SOURCE`):
/// the heads `[L, H, D]`, inverse-roped with `inv`.
fn attnMerge(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, parts: [3]A, splits: c_int, meta: A, inv: ?A) !A {
    const rd: c_int = if (inv != null) @intCast(m.cfg.dsv4_rope_head_dim) else 0;
    const periods = inv orelse try sc.zeros(&.{1}, .float32);
    const L = dim(parts[0], 0);
    const H = dim(parts[0], 1);
    const D = dim(parts[0], 3);
    const mc = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(mc);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(mc, &[_]c_int{ ci(L), ci(H), ci(D) }, 3, m.act));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(mc, ci(D), ci(H), ci(L)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(mc, ci(D), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(mc, "D", ci(D)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(mc, "S", splits));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(mc, "OT", m.act));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(mc, "RD", rd));
    const mv = mlx.mlx_vector_array_new_data(&[_]A{ parts[0], parts[1], parts[2], ly.sink, meta, periods }, 6);
    defer _ = mlx.mlx_vector_array_free(mv);
    var mo = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(mo);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&mo, m.attn_merge_kernel, mv, mc, sc.s));
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&o, mo, 0), &o);
}

/// Threadgroups a (row, head) splits its `rows` (window + selected) into: one
/// per 160 rows, swept on M5 Ultra at 80..1000.
pub fn attnSplits(rows: usize) c_int {
    return @intCast(@max(1, @min(8, rows / 160)));
}

/// `qt` (q_tail.zig): the heads' roped last channels [L, H, rope dims]; `q` is then the unroped heads.
pub const Proj = struct { q: A, kv: A, qr: A, qt: A = none };
/// Rows at `pos` -> the roped query heads, the window row (roped, fp8
/// round-trip) and the query latent the indexer reads.
pub fn qkvProj(sc: *Scope, m: *Dsv41Model, ly: *const Layer, periods: A, x: A, pos: A) !Proj {
    return qkvProjWith(sc, m, ly, periods, x, pos, false);
}
/// `qkvProj`; `tail` (q_tail.zig, a wide layer's): the heads left as `wq_b` wrote them and only their last
/// `dsv4_rope_head_dim` channels roped, apart (`Proj.qt`).
pub fn qkvProjWith(sc: *Scope, m: *Dsv41Model, ly: *const Layer, periods: A, x: A, pos: A, tail: bool) !Proj {
    const rows = try qkvRows(sc, m, ly, x);
    if (tail) {
        const qt = try ropeTailOnly(sc, m, rows.q, periods, pos);
        const row = try kvRow(sc, m, ly, periods, rows.kv, pos);
        return .{ .q = rows.q, .kv = row, .qr = rows.qr, .qt = qt };
    }
    return ropeProj(sc, m, ly, periods, rows, pos);
}

/// `qkvProj` before the rope: the query heads `[L, H, hd]`, the window row unnormed, the query latent.
pub fn qkvRows(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, x: A) !Proj {
    const c = &m.cfg;
    const qa, const kv = if (ly.q_kv) |*f| blk: {
        const y = (try pfint8.trunk(sc, m, ly, .q_kv, x, "wq_a+wkv")) orelse try f.apply(sc, x);
        const n = dim(y, -1);
        break :blk .{ try sc.slice(y, -1, 0, n - c.head_dim), try sc.slice(y, -1, n - c.head_dim, n) };
    } else .{ try ly.wq_a.apply(sc, x), try ly.wkv.apply(sc, x) };
    const qr = (try rmsRows(sc, qa, ly.q_norm, c.rms_norm_eps)) orelse try sc.rms(qa, ly.q_norm, c.rms_norm_eps);
    try trunkDump(sc, "qkv_in", x);
    try trunkDump(sc, "wq_b_in", qr);
    const qb = (try pfint8.trunk(sc, m, ly, .wq_b, qr, "wq_b")) orelse try ly.wq_b.apply(sc, qr);
    return .{ .q = try sc.reshape(qb, &.{ ci(dim(x, 0)), -1, ci(c.head_dim) }), .kv = kv, .qr = qr };
}

/// `MLX_SERVE_DSV41_PF_RMS_ROWS`: MLX's rms of `x` [L, n] (kernels/rms_rows.metal: its single-row kernel, its sums
/// and threadgroup) read where its rows lie, `x`'s row stride MLX's, so a slice of a wider projection is not copied
/// first; the same words. Null where it declines (the switch off, decode widths, another dtype or rank, rows wider
/// than MLX's single-row kernel takes).
pub fn rmsRows(sc: *Scope, x: A, w: A, eps: f32) !?A {
    if (!lev.onUnlessZero(.PF_RMS_ROWS) or !mlx.streamIsGpu(sc.s)) return null;
    const sh = mlx.getShape(x);
    if (sh.len != 2 or sh[0] < 64 or sh[1] < 4 or sh[1] > 4096) return null;
    const dt = mlx.mlx_array_dtype(x);
    if (dt != mlx.mlx_array_dtype(w) or (dt != .bfloat16 and dt != .float16 and dt != .float32) or mlx.getShape(w).len != 1) return null;
    const n: usize = @intCast(sh[1]);
    const tg = ((n + 3) / 4 + 31) / 32 * 32;
    if (rms_rows_k == null) {
        const iv = mlx.mlx_vector_string_new_data(&[_][*:0]const u8{ "x", "w", "eps" }, 3);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&[_][*:0]const u8{"out"}, 1);
        defer _ = mlx.mlx_vector_string_free(ov);
        const k = mlx.mlx_fast_metal_kernel_new("dsv41_rms_rows", iv, ov, rms_rows_source, "", false, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        rms_rows_k = k;
    }
    const ev = try sc.keep(mlx.mlx_array_new_data(&[_]f32{eps}, &[_]c_int{1}, 1, .float32));
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ sh[0], sh[1] }, 2, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(tg * @as(usize, @intCast(sh[0]))), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(tg), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "AX", ci(n)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    const iv = mlx.mlx_vector_array_new_data(&[_]A{ x, w, ev }, 3);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, rms_rows_k.?, iv, cfg, sc.s));
    _ = rms_rows_calls.fetchAdd(1, .monotonic);
    if (!rms_rows_logged.swap(true, .monotonic)) log.info(lev.line(.PF_RMS_ROWS) ++ " (rows {d}, width {d})\n", .{ sh[0], n });
    var o = mlx.mlx_array_new();
    return try sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
}
pub const rms_rows_source = kernelSource("plugins/deepseek_v41/kernels/rms_rows.metal");
var rms_rows_k: ?mlx.mlx_fast_metal_kernel = null;
var rms_rows_logged = std.atomic.Value(bool).init(false);
/// Strided rms launches taken (tests read it).
pub var rms_rows_calls = std.atomic.Value(usize).init(0);

/// `qkvRows`' rows at `pos` roped (the window row normed and fp8 round-tripped too).
pub fn ropeProj(sc: *Scope, m: *Dsv41Model, ly: *const Layer, periods: A, rows: Proj, pos: A) !Proj {
    return .{ .q = try ropeTail(sc, m, rows.q, periods, pos, 1.0), .kv = try kvRow(sc, m, ly, periods, rows.kv, pos), .qr = rows.qr };
}

/// `MLX_SERVE_DSV41_PF_KV_ROWS`: `kvRow` over a prompt's rows (more than `region_rows`) with one simdgroup a row
/// (`kernels/kv_rows.metal`, the same words); built on first use.
pub const KV_ROWS_SOURCE = kernelSource("plugins/deepseek_v41/kernels/kv_rows.metal");
pub const KV_ROWS_NSG = 8;
var kv_rows_kernel: ?mlx.mlx_fast_metal_kernel = null;
var kv_rows_logged = std.atomic.Value(bool).init(false);
/// `kvRow`'s rows served by the kv_rows kernel (a test's proof the switch engaged).
pub var kv_rows_calls = std.atomic.Value(usize).init(0);
/// The kv_rows test's planted bug: each rope pair's halves swapped.
pub var kv_rows_plant = false;

fn kvRows(sc: *Scope, m: *Dsv41Model, ly: *const Layer, periods: A, kv: A, pos: A, eps: A) !?A {
    const L = dim(kv, 0);
    const D = dim(kv, 1);
    const RD: usize = @intCast(m.cfg.dsv4_rope_head_dim);
    if (L <= region_rows or D % 32 != 0 or D > 1024 or RD % 2 != 0 or RD > D or (D - RD) % 32 != 0 or !mlx.streamIsGpu(sc.s)) return null;
    if (kv_rows_kernel == null) kv_rows_kernel = try buildKernel("dsv41_kv_rows", &.{ "x", "w", "periods", "off", "eps" }, &.{"out"}, KV_ROWS_SOURCE, FP8_HEADER);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(D) }, 2, mlx.mlx_array_dtype(kv)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32 * KV_ROWS_NSG, ci((L + KV_ROWS_NSG - 1) / KV_ROWS_NSG), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32 * KV_ROWS_NSG, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "D", ci(D)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "RD", ci(RD)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NSG", KV_ROWS_NSG));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "QAT", !m.qat_off));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", mlx.mlx_array_dtype(kv)));
    // The planted control: the rope's periods reversed, so each pair turns by another pair's angle.
    const per = if (kv_rows_plant) try sc.keep(blk: {
        var r = mlx.mlx_array_new();
        const n = mlx.getShape(periods)[0];
        var idx = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(idx);
        try mlx.check(mlx.mlx_arange(&idx, @floatFromInt(n - 1), -1, -1, .int32, sc.s));
        try mlx.check(mlx.mlx_take_axis(&r, periods, idx, 0, sc.s));
        break :blk r;
    }) else periods;
    const iv = mlx.mlx_vector_array_new_data(&[_]A{ kv, ly.kv_norm, per, pos, eps }, 5);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kv_rows_kernel.?, iv, cfg, sc.s));
    var o = mlx.mlx_array_new();
    const y = try sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
    if (!kv_rows_logged.swap(true, .monotonic)) log.info(lev.line(.PF_KV_ROWS) ++ " (rows {d}, width {d})\n", .{ L, D });
    _ = kv_rows_calls.fetchAdd(1, .monotonic);
    return y;
}

/// The projected window row `kv` normed, roped and fp8 round-tripped.
pub fn kvRow(sc: *Scope, m: *Dsv41Model, ly: *const Layer, periods: A, kv: A, pos: A) !A {
    const L = dim(kv, 0);
    const D = dim(kv, 1);
    const eps = try sc.keep(mlx.mlx_array_new_data(&[_]f32{m.cfg.rms_norm_eps}, &[_]c_int{1}, 1, .float32));
    if (lev.onUnlessZero(.PF_KV_ROWS)) if (try kvRows(sc, m, ly, periods, kv, pos, eps)) |y| return y;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(D) }, 2, mlx.mlx_array_dtype(kv)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(D), ci(L), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(D), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "RD", @intCast(m.cfg.dsv4_rope_head_dim)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "QAT", !m.qat_off));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", mlx.mlx_array_dtype(kv)));
    const iv = mlx.mlx_vector_array_new_data(&[_]A{ kv, ly.kv_norm, periods, pos, eps }, 5);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, m.kv_row_kernel, iv, cfg, sc.s));
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
}

/// Attention heads `o` [L, H, hd] at `pos` back to the stream: the inverse
/// rope, the grouped `wo_a`, then `wo_b`.
pub fn attnOut(sc: *Scope, m: *Dsv41Model, ly: *const Layer, inv: A, o: A, pos: A) !A {
    return attnOutRoped(sc, m, ly, try ropeTail(sc, m, o, inv, pos, 1.0));
}

/// `attnOut` of heads already inverse-roped.
pub fn attnOutRoped(sc: *Scope, m: *Dsv41Model, ly: *const Layer, r: A) !A {
    const L = dim(r, 0);
    // A stage's whole groups under a tensor split; an outside plugin's `wo_a` (no `w`) the config's.
    const og = if (ly.wo_a.ext != null) m.cfg.dsv4_o_groups else dim(ly.wo_a.w, 0);
    return ly.wo_b.apply(sc, try attnOutA(sc, m, ly, try sc.transpose(try sc.reshape(r, &.{ ci(L), ci(og), -1 }), &.{ 1, 0, 2 }), null)); // [og, L, in]
}

/// The grouped `wo_a` of heads already grouped and inverse-roped `[og, L, in]`: `[L, og * o_lora]` in `m.act`.
pub fn attnOutA(sc: *Scope, m: *Dsv41Model, ly: *const Layer, ob: A, dense_wo_a: ?A) !A {
    return sc.reshape(try attnOutAGroups(sc, m, ly, ob, dense_wo_a), &.{ ci(dim(ob, 1)), -1 });
}

/// `attnOutA` with each row's groups apart, `[L, og, o_lora]`: a view of the matmul's `[og, L, o_lora]`, so a wide
/// layer's join of its spans copies it once (`MLX_SERVE_DSV41_WOA_JOIN`).
pub fn attnOutAGroups(sc: *Scope, m: *Dsv41Model, ly: *const Layer, ob: A, dense_wo_a: ?A) !A {
    const L = dim(ob, 1);
    // An outside plugin's groups: its grouped linear reads `[L, og, in]`.
    if (ly.wo_a.ext) |*e| return sc.astype(try sc.keep(try e.matmul(try sc.transpose(ob, &.{ 1, 0, 2 }), sc.s)), m.act);
    const wd = dense_wo_a orelse if (ly.wo_a.s.ctx == null) ly.wo_a.w else if (ly.wo_a.denseAt(L)) try ly.wo_a.dense(sc, mlx.mlx_array_dtype(ob)) else none;
    const oa = if (wd.ctx != null)
        try sc.matmul(ob, try sc.transpose(wd, &.{ 0, 2, 1 }))
    else blk: {
        var ro = mlx.mlx_array_new();
        break :blk try sc.res(mlx.mlx_quantized_matmul(&ro, ob, ly.wo_a.w, ly.wo_a.s, ly.wo_a.b, true, mlx.mlx_optional_int.some(@intCast(ly.wo_a.qp.group_size)), mlx.mlx_optional_int.some(@intCast(ly.wo_a.qp.bits)), ly.wo_a.qp.mode.cstr(), sc.s), &ro);
    };
    return sc.astype(try sc.transpose(oa, &.{ 1, 0, 2 }), m.act);
}

/// `x` [L, K] f32 through the dense linear `l` in f32: decode rows read `l`
/// as stored (`DENSE_F32X_SOURCE`); wider inputs widen it (MLX promotes).
pub fn denseF32x(sc: *Scope, m: *const Dsv41Model, l: *const Lin, x: A) !A {
    if (l.ext != null) return l.apply(sc, x);
    const L = dim(x, 0);
    const N = dim(l.w, 0);
    const K = dim(x, 1);
    if (L > region_rows or l.s.ctx != null or mlx.mlx_array_dtype(l.w) == .float32 or K % 128 != 0 or N % dense_f32x_rps != 0 or !mlx.streamIsGpu(sc.s)) return l.apply(sc, x);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(N) }, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32, ci(N / dense_f32x_rps), ci(L)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "RPS", dense_f32x_rps));
    const iv = mlx.mlx_vector_array_new_data(&[_]A{ x, l.w }, 2);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, m.dense_f32x_kernel, iv, cfg, sc.s));
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
}

/// A KV source's compressor: pools each completed group of `ratio` tokens
/// into one latent (softmax gate in f32 above ratio 1), publishes index keys
/// from the latent before rope when this layer owns them, then ropes the
/// latent at its group's first position and stores it fp4-simulated.
pub fn compress(sc: *Scope, m: *Dsv41Model, st: *State, li: usize, cw: *const Comp, x: A, p0: usize) !void {
    return compressFrom(sc, m, st, li, cw, try compProj(sc, m, li, cw, x), p0);
}

/// The compressor's projection of `x` (`compress`'s): pooling runs in f32, weights included (the reference promotes
/// them).
pub fn compProj(sc: *Scope, m: *Dsv41Model, li: usize, cw: *const Comp, x: A) !A {
    return if (m.layers[li].ratio == 1) try cw.wkv.apply(sc, x) else if (cw.wgate) |*g| blk: {
        const xf = try sc.astype(x, .float32);
        break :blk try sc.concat(&.{ try cw.wkv.apply(sc, xf), try g.apply(sc, xf) }, -1);
    } else try denseF32x(sc, m, &cw.wkv, try sc.astype(x, .float32));
}

/// `MLX_SERVE_DSV41_PF_COMP_BF16`: a wide prompt layer's compressor projection (wkv and wgate, f32 out) over all of its
/// rows `x` at once, each GEMM one launch with its MMA in bf16 (`gate_gemm.bf16F32`: x and the weights stored bf16, so
/// each product is exact in its f32 accumulator as in the TF32 chain's; the sums reordered), not a TF32 GEMM a span;
/// null where it declines (the switch off, ratio 1, a weight not dense bf16, x not bf16, no NAX). A resident pack's kv
/// and gate rows are one fused weight (`poolLin`): one launch; an outside plugin's two apart: one each, joined.
fn compProjBf16(sc: *Scope, m: *const Dsv41Model, li: usize, cw: *const Comp, x: A) !?A {
    if (!lev.onUnlessZero(.PF_COMP_BF16) or m.layers[li].ratio <= 1 or m.trace != null) return null;
    const dense = struct {
        fn bf16(l: *const Lin) bool {
            return l.ext == null and l.s.ctx == null and mlx.mlx_array_dtype(l.w) == .bfloat16;
        }
    }.bf16;
    const nax = device.naxAvailable();
    const hd: usize = m.cfg.head_dim;
    var kv = none;
    var gt = none;
    if (cw.wgate) |*g| {
        if (!dense(&cw.wkv) or !dense(g)) return null;
        kv = try sc.keep((try ggemm.bf16F32(sc.s, x, cw.wkv.w, nax, .blocked)) orelse return null);
        gt = try sc.keep((try ggemm.bf16F32(sc.s, x, g.w, nax, .blocked)) orelse return null);
    } else {
        if (!dense(&cw.wkv) or dim(cw.wkv.w, 0) != 2 * hd) return null;
        const y = try sc.keep((try ggemm.bf16F32(sc.s, x, cw.wkv.w, nax, .blocked)) orelse return null);
        if (!comp_bf16_plant) {
            kv = y;
        } else {
            kv = try sc.slice(y, -1, 0, hd);
            gt = try sc.slice(y, -1, hd, 2 * hd);
        }
    }
    if (!comp_bf16_logged.swap(true, .monotonic)) log.info(lev.line(.PF_COMP_BF16) ++ " (layer {d}, {d} rows)\n", .{ li, dim(x, 0) });
    _ = comp_bf16_count.fetchAdd(1, .monotonic);
    if (gt.ctx == null) return kv;
    return try sc.concat(if (comp_bf16_plant) &.{ gt, kv } else &.{ kv, gt }, -1);
}
/// `MLX_SERVE_DSV41_PF_COMP_BF16`'s planted bug (its test): the gate's columns where the kv's go.
pub var comp_bf16_plant = false;
var comp_bf16_logged = std.atomic.Value(bool).init(false);
/// `MLX_SERVE_DSV41_PF_COMP_BF16`'s layers served (the tests' engagement count).
pub var comp_bf16_count = std.atomic.Value(usize).init(0);

/// `compressFrom` on the fused pool step (`decode/idx_score.zig`); false (nothing moved) where it declines.
fn compressFused(sc: *Scope, m: *Dsv41Model, st: *State, li: usize, proj: A, p0: usize) !bool {
    const k = &(m.dec.idx_score orelse return false);
    const ls = &st.layers[li];
    const p = (try dkern.idx_score.pool(sc, m, k, li, proj, ls.pend_kv, ls.pend_gate, p0)) orelse return false;
    if (m.layers[li].ratio > 1) {
        if (st.verify) |*v| {
            // A verify keeps every row from the open group's first on, as `compressFrom` does.
            const hd = m.cfg.head_dim;
            var kv = try sc.slice(proj, -1, 0, hd);
            var gate = try sc.slice(proj, -1, hd, 2 * hd);
            if (ls.pend_kv.ctx != null) {
                kv = try sc.concat(&.{ ls.pend_kv, kv }, 0);
                gate = try sc.concat(&.{ ls.pend_gate, gate }, 0);
            }
            v.pend_kv[li] = sc.out(kv);
            v.pend_gate[li] = sc.out(gate);
        }
        if (ls.pend_kv.ctx != null) _ = mlx.mlx_array_free(ls.pend_kv);
        if (ls.pend_gate.ctx != null) _ = mlx.mlx_array_free(ls.pend_gate);
        ls.pend_kv = if (p.pend_kv.ctx != null) sc.out(p.pend_kv) else none;
        ls.pend_gate = if (p.pend_gate.ctx != null) sc.out(p.pend_gate) else none;
    }
    if (p.idx_k.ctx != null) try ls.idx_k.?.append(p.idx_k, sc.s);
    if (p.comp.ctx != null) try ls.comp.?.append(p.comp, sc.s);
    return true;
}

/// `compress` from the rows' projection `proj`: `[L, head_dim]` at ratio 1, the kv then gate rows `[L, 2 head_dim]` f32
/// above it.
fn compressFrom(sc: *Scope, m: *Dsv41Model, st: *State, li: usize, cw: *const Comp, proj: A, p0: usize) !void {
    const c = &m.cfg;
    const ly = &m.layers[li];
    const ls = &st.layers[li];
    const r: usize = ly.ratio;
    var latent = none;
    if (r == 1) {
        latent = try sc.rms(proj, cw.norm, c.rms_norm_eps);
    } else {
        const hd = c.head_dim;
        const kvg = proj;
        var kv = try sc.slice(kvg, -1, 0, hd);
        var gate = try sc.slice(kvg, -1, hd, 2 * hd);
        if (ls.pend_kv.ctx != null) {
            kv = try sc.concat(&.{ ls.pend_kv, kv }, 0);
            gate = try sc.concat(&.{ ls.pend_gate, gate }, 0);
        }
        if (st.verify) |*v| {
            v.pend_kv[li] = sc.out(kv);
            v.pend_gate[li] = sc.out(gate);
        }
        const total = dim(kv, 0);
        const g = total / r;
        const full = g * r;
        const new_kv = if (full < total) sc.out(try sc.slice(kv, 0, full, total)) else none;
        const new_gate = if (full < total) sc.out(try sc.slice(gate, 0, full, total)) else none;
        if (ls.pend_kv.ctx != null) _ = mlx.mlx_array_free(ls.pend_kv);
        if (ls.pend_gate.ctx != null) _ = mlx.mlx_array_free(ls.pend_gate);
        ls.pend_kv = new_kv;
        ls.pend_gate = new_gate;
        if (g == 0) return;
        const kg = try sc.reshape(try sc.slice(kv, 0, 0, full), &.{ ci(g), ci(r), ci(hd) });
        const gg = try sc.reshape(try sc.slice(gate, 0, 0, full), &.{ ci(g), ci(r), ci(hd) });
        const pooled = try sc.sum(try sc.mul(kg, try sc.softmax(gg, 1)), 1, false);
        latent = try sc.rms(try sc.astype(pooled, m.act), cw.norm, c.rms_norm_eps);
    }
    const g0 = p0 / r;
    if (ly.idx) |*iw| if (iw.wk) |*wk| {
        var k = try sc.rms(try rowLinear(sc, wk, latent), iw.k_norm, c.rms_norm_eps);
        k = try ropeQat(sc, m, k, m.rope_yarn.fwd, try sc.i(ci(g0)), @floatFromInt(r), .fp4_ue8m0, null);
        try ls.idx_k.?.append(k, sc.s);
    };
    const rot = try ropeQat(sc, m, latent, m.rope_yarn.fwd, try sc.i(ci(g0)), @floatFromInt(r), .fp4_e4m3, null);
    try ls.comp.?.append(rot, sc.s);
}

/// MLX_SERVE_DSV41_PF_COMP_PASS: `compressFrom` once over the whole pass's projection `proj` (`[L, 2 head_dim]`, or
/// `[L, head_dim]` at ratio 1) for spans `sp`: every op but the index keys' linear works per element, group or row, so
/// it gives the span-by-span calls' words over all rows at once; that linear runs on each span's own groups, as the
/// span-by-span calls run it (MLX picks its kernel by row count).
fn compressPass(sc: *Scope, m: *Dsv41Model, st: *State, li: usize, cw: *const Comp, proj: A, sp: *const Spans) !void {
    const c = &m.cfg;
    const ly = &m.layers[li];
    const ls = &st.layers[li];
    const r: usize = ly.ratio;
    const pend0: usize = if (ls.pend_kv.ctx != null) dim(ls.pend_kv, 0) else 0;
    var latent = none;
    if (r == 1) {
        latent = try sc.rms(proj, cw.norm, c.rms_norm_eps);
    } else {
        const hd = c.head_dim;
        var kv = try sc.slice(proj, -1, 0, hd);
        var gate = try sc.slice(proj, -1, hd, 2 * hd);
        if (ls.pend_kv.ctx != null) {
            kv = try sc.concat(&.{ ls.pend_kv, kv }, 0);
            gate = try sc.concat(&.{ ls.pend_gate, gate }, 0);
        }
        const total = dim(kv, 0);
        const g = total / r;
        const full = g * r;
        const new_kv = if (full < total) sc.out(try sc.slice(kv, 0, full, total)) else none;
        const new_gate = if (full < total) sc.out(try sc.slice(gate, 0, full, total)) else none;
        if (ls.pend_kv.ctx != null) _ = mlx.mlx_array_free(ls.pend_kv);
        if (ls.pend_gate.ctx != null) _ = mlx.mlx_array_free(ls.pend_gate);
        ls.pend_kv = new_kv;
        ls.pend_gate = new_gate;
        if (g == 0) return;
        const kg = try sc.reshape(try sc.slice(kv, 0, 0, full), &.{ ci(g), ci(r), ci(hd) });
        const gg = try sc.reshape(try sc.slice(gate, 0, 0, full), &.{ ci(g), ci(r), ci(hd) });
        const pooled = try sc.sum(try sc.mul(kg, try sc.softmax(gg, 1)), 1, false);
        latent = try sc.rms(try sc.astype(pooled, m.act), cw.norm, c.rms_norm_eps);
    }
    const g0 = sp.p0 / r + @intFromBool(comp_pass_plant);
    if (ly.idx) |*iw| if (iw.wk) |*wk| {
        // span k's groups: those its rows complete, after the rows pending before it
        const parts = try sc.a.alloc(A, sp.xs.len);
        defer sc.a.free(parts);
        var n: usize = 0;
        for (0..sp.xs.len) |k| {
            const lo, const hi = sp.bounds(k);
            const a = (pend0 + lo) / r;
            const b = (pend0 + hi) / r;
            if (b > a) {
                parts[n] = try rowLinear(sc, wk, try sc.slice(latent, 0, a, b));
                n += 1;
            }
        }
        if (n > 0) {
            var k = try sc.rms(if (n == 1) parts[0] else try sc.concat(parts[0..n], 0), iw.k_norm, c.rms_norm_eps);
            k = try ropeQat(sc, m, k, m.rope_yarn.fwd, try sc.i(ci(g0)), @floatFromInt(r), .fp4_ue8m0, null);
            try ls.idx_k.?.append(k, sc.s);
        }
    };
    const rot = try ropeQat(sc, m, latent, m.rope_yarn.fwd, try sc.i(ci(g0)), @floatFromInt(r), .fp4_e4m3, null);
    try ls.comp.?.append(rot, sc.s);
    _ = comp_pass_count.fetchAdd(1, .monotonic);
    if (!comp_pass_logged.swap(true, .monotonic)) log.info(lev.line(.PF_COMP_PASS) ++ " (layer {d}, {d} rows)\n", .{ li, dim(proj, 0) });
}
var comp_pass_logged = std.atomic.Value(bool).init(false);
/// `MLX_SERVE_DSV41_PF_COMP_PASS`'s layers served (its test's meter) and its planted bug (the groups' rope a row late).
pub var comp_pass_count = std.atomic.Value(usize).init(0);
pub var comp_pass_plant = false;

/// MLX_SERVE_DSV41_PF_IDX_PASS: the indexer's head weights `x . l^T` over a whole pass on kernels/idx_wproj.metal
/// (the model's 32 heads and 5,120 hidden compiled in), null where it does not serve (another shape or dtype, a
/// quantized or outside linear, decode widths, no GPU or NAX).
pub fn idxHeadWeights(sc: *Scope, l: *const Lin, x: A) !?A {
    if (l.ext != null or l.s.ctx != null or !mlx.streamIsGpu(sc.s) or !device.naxAvailable()) return null;
    if (mlx.mlx_array_dtype(l.w) != .bfloat16 or mlx.mlx_array_dtype(x) != .bfloat16) return null;
    const ws = mlx.getShape(l.w);
    const xs = mlx.getShape(x);
    if (ws.len != 2 or ws[0] != idx_wproj_n or ws[1] != idx_wproj_k or xs.len != 2 or xs[1] != idx_wproj_k or xs[0] <= region_rows) return null;
    if (idx_wproj_kernel == null) idx_wproj_kernel = try buildKernel("dsv41_idx_wproj", &.{ "x", "w" }, &.{"y"}, IDX_WPROJ_SOURCE, IDX_WPROJ_HEADER);
    const L: usize = @intCast(xs[0]);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), idx_wproj_n }, 2, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 256, ci((L + 15) / 16), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "OT", .bfloat16));
    const iv = mlx.mlx_vector_array_new_data(&[_]A{ x, l.w }, 2);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, idx_wproj_kernel.?, iv, cfg, sc.s));
    var o = mlx.mlx_array_new();
    return try sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
}
pub const IDX_WPROJ_SOURCE = kernelSource("plugins/deepseek_v41/kernels/idx_wproj.metal");
pub const IDX_WPROJ_HEADER = @import("decode/attn.zig").HEADER;
pub const idx_wproj_n: c_int = 32;
pub const idx_wproj_k: c_int = 5120;
var idx_wproj_kernel: ?mlx.mlx_fast_metal_kernel = null;
var idx_pass_logged = std.atomic.Value(bool).init(false);
/// `MLX_SERVE_DSV41_PF_IDX_PASS`'s layers served (its test's meter) and its planted bug (the queries' rope a row late).
pub var idx_pass_count = std.atomic.Value(usize).init(0);
pub var idx_pass_plant = false;
/// Its test's exact half: the queries over the pass, the head weights still MLX's GEMM per span.
pub var idx_pass_mlx_w = false;

/// The `k` largest scores of each row as int32 indices (ascending, ties to
/// the lower index); `Scope.topk` off the GPU.
pub fn topkRows(sc: *Scope, m: *const Dsv41Model, x: A, k: usize) !A {
    if (!mlx.streamIsGpu(sc.s) or mlx.mlx_array_ndim(x) != 2) return sc.astype(try sc.topk(x, k), .int32);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(dim(x, 0)), ci(k) }, 2, .int32));
    const tg = ci(m.topk_tg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, tg, ci(dim(x, 0)), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TG", tg));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", ci(k)));
    const iv = mlx.mlx_vector_array_new_data(&[_]A{try sc.astype(x, .float32)}, 1);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, m.topk_kernel, iv, cfg, sc.s));
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
}

/// The top-`index_topk` compressed entries each query keeps (-1 = none),
/// scored against the latest index-key owner's keys. The candidate source
/// also publishes its pinned top blocks; later index sources score only
/// inside them.
pub fn indexer(sc: *Scope, m: *Dsv41Model, st: *State, li: usize, iw: *const Idx, x: A, qr: A, p0: usize, sh: *Shared) !A {
    const c = &m.cfg;
    const L = dim(x, 0);
    const q = try ropeQat(sc, m, try sc.reshape(try iw.wq_b.apply(sc, qr), &.{ ci(L), ci(c.dsv4_index_n_heads), ci(c.dsv4_index_head_dim) }), m.rope_yarn.fwd, try sc.i(ci(p0)), 1.0, .fp4_ue8m0, .float32);
    return indexerQ(sc, m, st, li, try rowLinear(sc, &iw.weights_proj, x), q, p0, sh);
}
/// the widest call the indexer's linears give the gemv twin, a verify's widest (5 drafts and the bonus
/// row; the twin itself takes up to gemv_twin.zig's `max_rows`, its `served` table's launches measured at 2..6).
const dec_twin_rows: usize = 6;
/// `l`, a plain half-type linear (the indexer's head weights `weights_proj` over the step's rows, the KV
/// sources' index keys `wk` over the groups the step completes), over 2..`dec_twin_rows` rows (a verify's) on the batched
/// gemv twin, each row MLX's M=1 words, so a decode row gets the same words at any verify width (MLX itself: gemv for
/// one row, gemv_wide for 2..15, its GEMM past them). One row, wider calls, and where the twin declines: `l.apply` (one
/// row: MLX's gemv).
fn rowLinear(sc: *Scope, l: *const Lin, x: A) !A {
    const rows = dim(x, 0);
    if (l.ext == null and l.s.ctx == null and rows >= 2 and rows <= dec_twin_rows) if (try gtwin.linear(sc.s, x, l.w)) |y| return try sc.keep(y);
    return l.apply(sc, x);
}

/// `indexer` from the rows' roped, round-tripped index queries `q` [L, heads, dim] f32 and head weights `w` [L, heads].
fn indexerQ(sc: *Scope, m: *Dsv41Model, st: *State, li: usize, w: A, q: A, p0: usize, sh: *Shared) !A {
    const c = &m.cfg;
    const L = dim(q, 0);
    const r: usize = m.ratio(li);
    const nb = (p0 + L) / r;
    const ih = c.dsv4_index_n_heads;
    const ihd = c.dsv4_index_head_dim;
    const owner = m.latest(li, Dsv41Model.isOwner);
    const keys = try sc.keep(try st.layers[owner].idx_k.?.view(nb, sc.s));
    if (rowsServe(m, .indexer, L, st.verify != null)) if (try indexerFused(sc, m, li, w, q, keys, p0, r, sh)) |picks| return picks;
    exactMissAt(m, li, .indexer, st.verify != null, L);
    const wscale = 1.0 / @sqrt(@as(f32, @floatFromInt(ihd))) / @sqrt(@as(f32, @floatFromInt(ih)));
    // A query sees the groups that end at or before it.
    var scores = try indexScores(sc, m, q, keys, w, wscale, p0, r); // [L, nb]
    const lens_h = try sc.a.alloc(i32, L);
    defer sc.a.free(lens_h);
    for (lens_h, 0..) |*v, l| v.* = @intCast((p0 + l + 1) / r);
    const lens_i = try sc.ints(lens_h, &.{ ci(L), 1 });
    const ninf = try sc.f(-std.math.inf(f32));

    const cand_src = c.dsv41_candidate_source;
    const bs: usize = c.dsv41_candidate_block_size;
    const n_blocks = (nb + bs - 1) / bs;
    const kb: usize = c.dsv41_candidate_topk_blocks;
    if (cand_src >= 0 and li == @as(usize, @intCast(cand_src)) and n_blocks <= kb) {
        // Every block is kept; the ones it would mask are all -inf in the later sources too (same ratio).
        sh.cand = none;
    } else if (cand_src >= 0 and li == @as(usize, @intCast(cand_src))) {
        var padded = scores;
        if (n_blocks * bs > nb) padded = try sc.concat(&.{ scores, try sc.broadcast(ninf, &.{ ci(L), ci(n_blocks * bs - nb) }) }, -1);
        var blocks = try sc.max(try sc.reshape(padded, &.{ ci(L), ci(n_blocks), ci(bs) }), -1, false);
        // The block holding the query's newest group is only partly full: pin it.
        const last = try sc.op1(mlx.mlx_floor, try sc.div(try sc.astype(try sc.sub(lens_i, try sc.i(1)), .float32), try sc.f(@floatFromInt(bs))));
        const bidx = try sc.reshape(try sc.arange(0, n_blocks), &.{ 1, ci(n_blocks) });
        blocks = try sc.where(try sc.op2(mlx.mlx_equal, try sc.astype(bidx, .float32), last), try sc.f(std.math.inf(f32)), blocks);
        const chosen = try topkRows(sc, m, blocks, kb);
        const reach = try sc.op2(mlx.mlx_greater, try sc.takeAlong(blocks, chosen, -1), ninf);
        var o = mlx.mlx_array_new();
        sh.cand = try sc.res(mlx.mlx_put_along_axis(&o, try sc.zeros(&.{ ci(L), ci(n_blocks) }, .bool_), chosen, reach, -1, sc.s), &o);
    } else if (cand_src >= 0 and li > @as(usize, @intCast(cand_src)) and sh.cand.ctx != null) {
        if (mlx.mlx_array_dtype(sh.cand) != .bool_) return error.Dsv41CandidateIds;
        var o = mlx.mlx_array_new();
        const rep = try sc.res(mlx.mlx_repeat_axis(&o, sh.cand, ci(bs), -1, sc.s), &o);
        scores = try sc.where(try sc.slice(rep, -1, 0, nb), scores, ninf);
    }
    const k = @min(@as(usize, c.dsv4_index_topk), nb);
    const idx = try topkRows(sc, m, scores, k);
    // Every pick is a group the query sees once all of the chunk's rows see all nb groups.
    const picked = if (lens_h[0] == nb) idx else try sc.where(try sc.op2(mlx.mlx_less, idx, lens_i), idx, try sc.i(-1));
    if (m.trace) |t| {
        var o = mlx.mlx_array_new();
        try t.put("topk_{d}", .{li}, try sc.res(mlx.mlx_sort_axis(&o, picked, -1, sc.s), &o));
    }
    return picked;
}

/// `indexerQ` on the fused score and top-k kernels; null (nothing moved) where they decline. The candidate source's
/// blocks then travel as ids `[L, kb]` i32, which only this path reads (the chain's are a bool mask).
fn indexerFused(sc: *Scope, m: *Dsv41Model, li: usize, w: A, q: A, keys: A, p0: usize, r: usize, sh: *Shared) !?A {
    if (m.trace != null) return null;
    const ks = &(m.dec.idx_score orelse return null);
    const kt = &(m.dec.topk orelse return null);
    const src = m.cfg.dsv41_candidate_source;
    const made = src >= 0 and li == @as(usize, @intCast(src));
    const cand = if (src >= 0 and li > @as(usize, @intCast(src))) sh.cand else none;
    if (cand.ctx != null and mlx.mlx_array_dtype(cand) != .int32) return null;
    const scores = (try dkern.idx_score.scores(sc, m, ks, q, w, keys, p0, r, if (cand.ctx != null) cand else null)) orelse return null;
    const out = (try dkern.topk.select(sc, m, kt, .{ .scores = scores, .cand = cand, .p0 = p0, .ratio = r, .made = made })) orelse
        return if (cand.ctx != null) error.Dsv41CandidateIds else null;
    if (made) sh.cand = out.cand;
    return out.picks;
}

// ── MoE ──────────────────────────────────────────────────────────────────

pub fn gatherMm(sc: *Scope, x: A, b: *const Bank, lhs: A, idx: A, sorted: bool) !A {
    if (b.qp.mode == .gguf) return sc.keep(try gguf_kernels.gatherLinear(gguf_kernels.infoOf(b.w, b.s).?, x, b.w, lhs, idx, sorted, sc.s));
    var o = mlx.mlx_array_new();
    if (b.s.ctx == null) return sc.res(mlx.mlx_gather_mm(&o, x, try sc.transpose(b.w, &.{ 0, 2, 1 }), lhs, idx, sorted, sc.s), &o);
    return sc.res(mlx.mlx_gather_qmm(&o, x, b.w, b.s, b.b, lhs, idx, true, mlx.mlx_optional_int.some(@intCast(b.qp.group_size)), mlx.mlx_optional_int.some(@intCast(b.qp.bits)), b.qp.mode.cstr(), .{ .ctx = null }, sorted, sc.s), &o);
}

pub fn gateUp(sc: *Scope, e: *const Experts, x: A, lhs: A, idx: A, sorted: bool) ![2]A {
    const gu = e.gu orelse return .{
        try expertScaled(sc, try gatherMm(sc, x, &e.gate, lhs, idx, sorted), e.scale[0], idx),
        try expertScaled(sc, try gatherMm(sc, x, &e.up, lhs, idx, sorted), e.scale[1], idx),
    };
    const y = try gatherMm(sc, x, &gu, lhs, idx, sorted);
    const n = dim(y, -1) / 2;
    return .{ try expertScaled(sc, try sc.slice(y, -1, 0, n), e.scale[0], idx), try expertScaled(sc, try sc.slice(y, -1, n, 2 * n), e.scale[1], idx) };
}

/// `y` (a gather's rows for the experts `idx`, rounded to its dtype) times each row's expert scale, rounded again (the
/// SDK block's `scaleExperts`); `y` itself without one.
fn expertScaled(sc: *Scope, y: A, scale: ?A, idx: A) !A {
    const v = scale orelse return y;
    var s = try sc.take(v, idx, 0);
    while (mlx.getShape(s).len < mlx.getShape(y).len) s = try sc.expand(s, -1);
    return sc.mul(y, s);
}

/// Routing weights `wts` (f32) for the experts `idx` with the layer's down scales on them (f32), as the SDK block puts
/// ModelOpt's down scale on the route; `wts` itself without them.
pub fn routeScaled(sc: *Scope, ly: *const Layer, idx: A, wts: A) !A {
    const v = ly.experts.scale[2] orelse return wts;
    return sc.mul(wts, try sc.take(v, idx, 0));
}

pub const MOE_GU_INS = [_][*:0]const u8{ "x", "w", "scales", "biases", "sw", "sscales", "sbiases", "inds", "wts", "lim" };
pub const MOE_DN_INS = [_][*:0]const u8{ "x", "w", "scales", "biases", "sw", "sscales", "sbiases", "inds", "res", "post", "comb" };

/// One token's FFN after its norm, as two kernels (`MOE_GU_SOURCE`,
/// `MOE_DN_SOURCE`): the routed and shared experts and the hc expand of `x1`
/// with `sp`, the new stream `hcExpand` returns; null where they do not apply
/// (rows, formats, an f32 stream).
pub fn ffnDecode(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, h: A, idx: A, wts: A, x1: A, sp: *const Split) !?A {
    if (ly.experts.gate.qp.mode == .gguf) return ffnDecodeGguf(sc, m, ly, h, idx, wts, x1, sp);
    const gu = ly.experts.gu orelse return null;
    const sgu = ly.shared_gu orelse return null;
    const dn = &ly.experts.down;
    const sdn = &ly.shared[2];
    if (fp4Decode(m)) |kf| if (try fp4Up(sc, m, kf, ly, h, idx, wts)) |act|
        if (try dkern.moe_fp4.moeDown(sc, kf, ly, act, idx, x1, sp)) |y| return y;
    if (m.dec.moe_up) |ku| if (m.dec.moe_down) |kd| if (ly.experts.views) |v| if (try dkern.moe_up.moeUp(sc, m, ku, ly, h, idx, wts)) |act|
        if (try dkern.moe_down.moeDown(sc, kd, m.dec.moe_down_rb, &v[1], sdn, act, idx, x1, sp)) |y| return y;
    if (dim(h, 0) != 1 or mlx.mlx_array_dtype(h) == .float32 or !mlx.streamIsGpu(sc.s)) return null;
    for ([_]QuantParams{ gu.qp, dn.qp, sgu.qp, sdn.qp }, [_]A{ gu.b, dn.b, sgu.b, sdn.b }, 0..) |qp, b, i| {
        if (i >= 2 and qp.mode == .mxfp8 and qp.bits == 8 and qp.group_size == 32) continue;
        if (b.ctx == null or qp.mode != .affine) return null;
        if (!(qp.bits == 2 or qp.bits == 3 or qp.bits == 4 or qp.bits == 8) or qp.group_size % (if (qp.bits == 3) 8 else 32 / qp.bits) != 0) return null;
    }
    const k = dim(idx, 1);
    const d = dim(h, 1);
    const inter = @divExact(dim(gu.w, 1), 2);
    if (inter % moe_rps != 0 or d % moe_rps != 0) return null;
    const lim = try sc.keep(mlx.mlx_array_new_data(&[_]f32{m.cfg.dsv4_swiglu_limit}, &[_]c_int{1}, 1, .float32));
    const flat = try sc.reshape(idx, &.{ci(k)});
    const dt = mlx.mlx_array_dtype(h);
    const vgu, const vdn = ly.experts.views orelse .{ gu, dn.* };
    // mxfp8 has no biases: its scales fill the input the MX dot never reads.
    const sgb = if (sgu.b.ctx == null) sgu.s else sgu.b;
    const sdb = if (sdn.b.ctx == null) sdn.s else sdn.b;
    const act = try moeKernel(sc, m.moe_gu_kernel, &.{ h, vgu.w, vgu.s, vgu.b, sgu.w, sgu.s, sgb, flat, try sc.reshape(wts, &.{ci(k)}), lim }, &.{ ci(k + 1), ci(inter) }, dt, gu.qp, sgu.qp, d, inter, k);
    if (m.dec.moe_down) |kern| if (try dkern.moe_down.moeDown(sc, kern, m.dec.moe_down_rb, &vdn, sdn, try sc.reshape(act, &.{ 1, ci(k + 1), ci(inter) }), idx, x1, sp)) |y| return y;
    return try moeKernel(sc, m.moe_dn_kernel, &.{ act, vdn.w, vdn.s, vdn.b, sdn.w, sdn.s, sdb, flat, x1, sp.post, sp.comb }, mlx.getShape(x1), dt, dn.qp, sdn.qp, inter, d, k);
}

/// The fused fp4 MoE decode kernels where they serve: everywhere, unless `MLX_SERVE_DSV41_MOE_FP4_NAX=0` on a NAX GPU
/// (read each call; there `routed`'s gathers run).
pub fn fp4Decode(m: *const Dsv41Model) ?dkern.moe_fp4.Kernels {
    const k = m.dec.moe_fp4 orelse return null;
    if (device.naxAvailable() and !fp4NaxOn(lev.get(.MOE_FP4_NAX))) return null;
    return k;
}

/// `MLX_SERVE_DSV41_MOE_FP4_NAX`: unset or anything but `0` keeps the fused fp4 decode on a NAX GPU.
fn fp4NaxOn(raw: ?[*:0]const u8) bool {
    const v = raw orelse return true;
    return v[0] != '0';
}

test "dsv41 fused fp4 decode: on a NAX GPU by default, off only at MLX_SERVE_DSV41_MOE_FP4_NAX=0" {
    try std.testing.expect(fp4NaxOn(null));
    try std.testing.expect(fp4NaxOn("1"));
    try std.testing.expect(!fp4NaxOn("0"));
}

/// The fused gate/up launch with the layer's gate and up scales (its down scale already rides `wts`).
fn fp4Up(sc: *Scope, m: *const Dsv41Model, kf: dkern.moe_fp4.Kernels, ly: *const Layer, h: A, idx: A, wts: A) !?A {
    return dkern.moe_fp4.moeUpScaled(sc, m, kf, ly, h, idx, wts, .{ .gate = ly.experts.scale[0], .up = ly.experts.scale[1] });
}

/// Rows a simdgroup in the MoE kernels: swept on M5 Ultra over 1..8 rows and 1..4 simdgroups a threadgroup.
pub const moe_rps = 2;

pub const MOE_GU_GGUF_INS = [_][*:0]const u8{ "x", "wg", "wu", "sw", "sscales", "sbiases", "inds", "wts", "lim" };
pub const MOE_DN_GGUF_INS = [_][*:0]const u8{ "x", "w", "sw", "sscales", "sbiases", "inds", "res", "post", "comb" };

/// The GGUF MoE kernels' work split (swept on the DeepSeek-V4.1 Coder's decode): the gate+up's simdgroups a
/// threadgroup, an output row each (a threadgroup stages its type's grid once for all of them), the down's rows a
/// threadgroup (one simdgroup a slot).
pub const gguf_gu_sg = 8;
pub const gguf_dn_rb = 4;

/// Whether `dsv41_dots` reads a shared linear: mxfp8 at group 32, or affine with biases at a width it unpacks.
fn sharedDots(l: Lin) bool {
    const qp = l.qp;
    if (qp.mode == .mxfp8) return qp.bits == 8 and qp.group_size == 32;
    const vpw: u32 = switch (qp.bits) {
        2, 4, 8 => 32 / qp.bits,
        3, 5 => 8,
        6 => 4,
        else => return false,
    };
    return qp.mode == .affine and l.b.ctx != null and qp.group_size % vpw == 0;
}

/// `ffnDecode` with GGUF routed banks over up to `region_rows` decode rows: gate and up of one ggml type, the
/// down of another, the shared expert as `sharedDots` reads it.
fn ffnDecodeGguf(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, h: A, idx: A, wts: A, x1: A, sp: *const Split) !?A {
    const e = &ly.experts;
    const sgu = ly.shared_gu orelse return null;
    const sdn = ly.shared[2];
    const gi = gguf_kernels.infoOf(e.gate.w, e.gate.s) orelse return null;
    const ui = gguf_kernels.infoOf(e.up.w, e.up.s) orelse return null;
    const di = gguf_kernels.infoOf(e.down.w, e.down.s) orelse return null;
    // Q3_K's planted-scale nonfinite case is unexplained (docs/known-issues.md): routed until it is.
    if (gi.ty != ui.ty or gi.tiled != null or ui.tiled != null or di.tiled != null or gi.ty == .q3_k or di.ty == .q3_k) return null;
    const L = dim(h, 0);
    if (L > region_rows or mlx.mlx_array_dtype(h) == .float32 or !mlx.streamIsGpu(sc.s) or !sharedDots(sgu) or !sharedDots(sdn)) return null;
    const k = dim(idx, 1);
    const d = dim(h, 1);
    const inter = dim(e.gate.w, 1);
    if (d % gguf_dn_rb != 0 or d % 32 != 0 or inter % 32 != 0 or k + 1 > 32) return null;
    const gk = try gguf_kernels.pluginKernel("dsv41_moe_gu_gguf", &MOE_GU_GGUF_INS, MOE_GU_GGUF_SOURCE, MOE_HEADER, gi.ty);
    const dk = try gguf_kernels.pluginKernel("dsv41_moe_dn_gguf", &MOE_DN_GGUF_INS, MOE_DN_GGUF_SOURCE, MOE_HEADER, di.ty);
    const lim = try sc.keep(mlx.mlx_array_new_data(&[_]f32{m.cfg.dsv4_swiglu_limit}, &[_]c_int{1}, 1, .float32));
    const flat = try sc.reshape(idx, &.{ci(L * k)});
    const dt = mlx.mlx_array_dtype(h);
    // mxfp8 has no biases: its scales fill the input the MX dot never reads.
    const sgb = if (sgu.b.ctx == null) sgu.s else sgu.b;
    const sdb = if (sdn.b.ctx == null) sdn.s else sdn.b;
    const act = try ggufMoeKernel(sc, gk, &.{ h, e.gate.w, e.up.w, sgu.w, sgu.s, sgb, flat, try sc.reshape(wts, &.{ci(L * k)}), lim }, &.{ ci(L * (k + 1)), ci(inter) }, dt, gi.ty, sgu.qp, d, inter, k, L, dim(e.gate.w, 2), null);
    return try ggufMoeKernel(sc, dk, &.{ act, e.down.w, sdn.w, sdn.s, sdb, flat, x1, sp.post, sp.comb }, mlx.getShape(x1), dt, di.ty, sdn.qp, inter, d, k, L, dim(e.down.w, 2), mlx.getShape(x1)[1]);
}

/// One GGUF MoE launch over `rows` decode rows: `hc` null for the gate+up (a z per pair, then each row's shared
/// expert), the stream count for the down (a z per row, a simdgroup per slot).
pub fn ggufMoeKernel(sc: *Scope, kern: mlx.mlx_fast_metal_kernel, ins: []const A, shape: []const c_int, dt: mlx.mlx_dtype, ty: gguf_kernels.GgmlType, sqp: QuantParams, K: usize, N: usize, topk: usize, rows: usize, row_bytes: usize, hc: ?c_int) !A {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, shape.ptr, shape.len, dt));
    const sg: usize = if (hc == null) gguf_gu_sg else topk + 1;
    const per: usize = if (hc == null) gguf_gu_sg else gguf_dn_rb;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32, ci((N + per - 1) / per * sg), ci(if (hc == null) rows * (topk + 1) else rows)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, ci(sg), 1));
    for (gguf_kernels.layoutConsts(ty, ci(K), ci(row_bytes))) |c| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, c[0], c[1]));
    inline for (.{ .{ "RB", gguf_dn_rb }, .{ "N", N }, .{ "TOPK", topk }, .{ "SBITS", sqp.bits }, .{ "SGS", sqp.group_size } }) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, t[0], ci(t[1])));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "SMX", sqp.mode == .mxfp8));
    if (hc) |n| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HC", n));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, sc.s));
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
}

pub fn moeKernel(sc: *Scope, kern: mlx.mlx_fast_metal_kernel, ins: []const A, shape: []const c_int, dt: mlx.mlx_dtype, qp: QuantParams, sqp: QuantParams, K: usize, N: usize, topk: usize) !A {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, shape.ptr, shape.len, dt));
    const gu = shape.len == 2;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32, ci(N / moe_rps), if (gu) ci(topk + 1) else 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "RPS", moe_rps));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", ci(K)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N", ci(N)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TOPK", ci(topk)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BITS", @intCast(qp.bits)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "GS", @intCast(qp.group_size)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SBITS", @intCast(sqp.bits)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SGS", @intCast(sqp.group_size)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "SMX", sqp.mode == .mxfp8));
    if (!gu) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HC", shape[1]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, sc.s));
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
}

pub fn routed(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, x: A, idx: A, wts: A) !A {
    // An outside plugin's resident banks hold no MLX arrays here: every caller (a decode step, a fused block's
    // fallback, a compiled prompt region) reaches its math through this one arm.
    if (ly.experts.ext) |*e| return routedOutside(sc, m, e, x, idx, wts);
    const L = dim(x, 0);
    const k = dim(idx, 1);
    const d = dim(x, 1);
    const limit = m.cfg.dsv4_swiglu_limit;
    const e = &ly.experts;
    const uidx = try sc.astype(idx, .uint32);
    const xe = try sc.reshape(x, &.{ ci(L), 1, 1, ci(d) });
    const one = L == 1 and m.lhs_gu.ctx != null and k == dim(m.lhs_gu, 1);
    const gt, const up = try gateUp(sc, e, xe, if (one) m.lhs_gu else none, uidx, false); // [L, k, 1, inter] each
    const act = try sc.astype(try sc.mul(try clampedSwiglu(sc, gt, up, limit), try sc.reshape(wts, &.{ ci(L), ci(k), 1, 1 })), m.act);
    const dn = try gatherMm(sc, act, &e.down, if (one) m.lhs_dn else none, uidx, false); // [L, k, 1, d]
    return sc.sum(try sc.astype(try sc.reshape(dn, &.{ ci(L), ci(k), ci(d) }), .float32), 1, false);
}

/// A slot bank's projection over `in_dim` inputs: MXFP4 when it carries no biases, else the pack's affine width and
/// group, read off its packed and scale rows.
fn slotBank(p: streamed.Proj, in_dim: u64) Bank {
    if (p.biases.ctx == null) return .{ .w = p.w, .s = p.scales, .qp = .{ .bits = 4, .group_size = 32, .mode = .mxfp4 } };
    const packed_cols: u64 = @intCast(dim(p.w, -1));
    const scale_cols: u64 = @intCast(dim(p.scales, -1));
    return .{ .w = p.w, .s = p.scales, .b = p.biases, .qp = .{ .bits = @intCast(packed_cols * 32 / in_dim), .group_size = @intCast(in_dim / scale_cols) } };
}

/// A streamed bank's slots for one routed call (`sdk/weights/streamed.zig` `fetch`): per bank the source holds (its
/// prompt rows, its grown rows, its transient rows) the bank's arrays and, over `[L, k]`, each pair's row in it (0 for a
/// pair another bank serves) and whether it serves the pair (the masks partition the pairs); on the host, each pair's
/// bank and row (valid until the next fetch).
const Slots = struct { banks: [3]?Experts = @splat(null), idx: [3]A = @splat(none), mask: [3]A = @splat(none), kind: []const u8 = &.{}, row: []const u32 = &.{} };

fn fetchSlots(sc: *Scope, m: *const Dsv41Model, src: streamed.Routed, li: usize, idx: A) !Slots {
    const L = dim(idx, 0);
    const k = dim(idx, 1);
    const n = L * k;
    var host = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(host);
    try mlx.check(mlx.mlx_astype(&host, idx, .uint32, sc.s));
    try mlx.check(mlx.mlx_array_eval(host));
    const ids_u32 = (mlx.mlx_array_data_uint32(host) orelse return error.NoData)[0..n];
    if (n > streamed.max_call_ids) return error.StreamedCallTooWide;
    const ids = try sc.a.alloc(u16, n);
    defer sc.a.free(ids);
    for (ids, ids_u32) |*d, v| d.* = @intCast(v);
    const f = try src.math.trunk(src.ctx, @intCast(li), ids, &.{}).get();
    var out: Slots = .{ .kind = f.kind, .row = f.row };
    const rows = try sc.a.alloc(u32, n);
    defer sc.a.free(rows);
    const on = try sc.a.alloc(bool, n);
    defer sc.a.free(on);
    for (f.banks, 0..) |maybe, b| {
        const bk = maybe orelse continue;
        var any = false;
        for (0..n) |i| {
            on[i] = f.kind[i] == b;
            rows[i] = if (on[i]) f.row[i] else 0;
            any = any or on[i];
        }
        if (!any) continue;
        out.banks[b] = .{
            .gate = slotBank(bk.gate, m.cfg.hidden_size),
            .up = slotBank(bk.up, m.cfg.hidden_size),
            .down = slotBank(bk.down, m.cfg.moe_intermediate_size),
        };
        out.idx[b] = try sc.keep(mlx.mlx_array_new_data(rows.ptr, &[_]c_int{ ci(L), ci(k) }, 2, .uint32));
        out.mask[b] = try sc.keep(mlx.mlx_array_new_data(on.ptr, &[_]c_int{ ci(L), ci(k) }, 2, .bool_));
    }
    return out;
}

/// `y` where bank `b` serves the pair, else `acc` (`mask` broadcast over `y`'s trailing axes).
fn pick(sc: *Scope, acc: ?A, mask: A, y: A) !A {
    const a = acc orelse return y;
    var m = mask;
    while (mlx.getShape(m).len < mlx.getShape(y).len) m = try sc.expand(m, -1);
    return sc.where(m, y, a);
}

/// `routed`'s weighted rows `[L, k, 1, d]` over the slots, each bank's pairs through its own arrays; `li` runs the
/// activation as the compiled FFN stretch does (`Region.ffn_act`).
fn slotRows(sc: *Scope, m: *const Dsv41Model, sl: *const Slots, x: A, wts: A, li: ?usize) !A {
    const L = dim(x, 0);
    const k = dim(wts, 1);
    const d = dim(x, 1);
    const xe = try sc.reshape(x, &.{ ci(L), 1, 1, ci(d) });
    const one = L == 1 and m.lhs_gu.ctx != null and k == dim(m.lhs_gu, 1);
    var gt: ?A = null;
    var up: ?A = null;
    for (sl.banks, 0..) |maybe, b| if (maybe) |*e| {
        const g, const u = try gateUp(sc, e, xe, if (one) m.lhs_gu else none, sl.idx[b], false);
        gt = try pick(sc, gt, sl.mask[b], g);
        up = try pick(sc, up, sl.mask[b], u);
    };
    const act = if (li) |l| blk: {
        var o: [1]A = undefined;
        try runRegion(sc, m, l, .ffn_act, &.{ gt.?, up.?, wts }, &o);
        break :blk o[0];
    } else try sc.astype(try sc.mul(try clampedSwiglu(sc, gt.?, up.?, m.cfg.dsv4_swiglu_limit), try sc.reshape(wts, &.{ ci(L), ci(k), 1, 1 })), m.act);
    var dn: ?A = null;
    for (sl.banks, 0..) |maybe, b| if (maybe) |*e| {
        dn = try pick(sc, dn, sl.mask[b], try gatherMm(sc, act, &e.down, if (one) m.lhs_dn else none, sl.idx[b], false));
    };
    return dn.?;
}

/// `routed`'s sum of the weighted rows over k, in f32.
fn rowSum(sc: *Scope, rows: A) !A {
    const sh = mlx.getShape(rows);
    return sc.sum(try sc.astype(try sc.reshape(rows, &.{ sh[0], sh[1], sh[sh.len - 1] }), .float32), 1, false);
}

/// `moePrefill` over the slots, each gather in the kernel `moePrefill`'s takes: MLX (and the NAX gathers) choose it by
/// rows per expert, `n / E` over a bank of `E` rows, and a row's sums are that kernel's whatever else the call holds. At
/// `n / num_experts` >= 4 (the sorted row-block kernel) a bank's pairs run, sorted by row, in calls of `B` pairs with
/// `B / E` the same (padded with row 0's); below it, unsorted (the per-pair vector kernel, as MLX runs a sorted call
/// there). The rows come back in the router's order for the activation and the combine.
fn slotPrefill(sc: *Scope, m: *const Dsv41Model, sl: *const Slots, x: A, wts: A, sh: A) !A {
    const L = dim(x, 0);
    const k = dim(wts, 1);
    const d = dim(x, 1);
    const n = L * k;
    const dt = mlx.mlx_array_dtype(x);
    const q = n / m.cfg.num_experts;
    const blocked = n >= 16 and q >= 4;
    const a = sc.a;
    // Per call: its bank, its pairs (u32) and their rows; `inv[i]` = pair i's place in the calls' concatenated rows.
    const Call = struct { b: usize, pairs: A, rows: A, sorted: bool };
    var calls: std.ArrayList(Call) = .empty;
    defer calls.deinit(a);
    const inv = try a.alloc(u32, n);
    defer a.free(inv);
    const order = try a.alloc(u32, n);
    defer a.free(order);
    var at: u32 = 0;
    for (sl.banks, 0..) |maybe, b| if (maybe) |*e| {
        var cnt: usize = 0;
        for (0..n) |i| if (sl.kind[i] == b) {
            order[cnt] = @intCast(i);
            cnt += 1;
        };
        if (cnt == 0) continue;
        const own = order[0..cnt];
        const row = sl.row;
        std.sort.block(u32, own, row, struct {
            fn lt(r: []const u32, p: u32, q_: u32) bool {
                return r[p] < r[q_];
            }
        }.lt);
        const E: usize = @intCast(dim(e.gate.w, 0));
        const lo = @max(@as(usize, @intCast(q)) * E, 16);
        const hi = if (blocked) (@as(usize, @intCast(q)) + 1) * E - 1 else cnt;
        if (blocked and hi < lo) return error.StreamedBankTooFewRows;
        var off: usize = 0;
        while (off < cnt) {
            const take_n = @min(hi, cnt - off);
            const pad = if (blocked and take_n < lo) lo - take_n else 0;
            const B = pad + take_n;
            const bp = try a.alloc(u32, 2 * B);
            defer a.free(bp);
            @memset(bp, 0);
            for (own[off..][0..take_n], pad..) |i, j| {
                bp[j] = i;
                bp[B + j] = row[i];
                inv[i] = at + @as(u32, @intCast(j));
            }
            try calls.append(a, .{
                .b = b,
                .pairs = try sc.keep(mlx.mlx_array_new_data(bp.ptr, &[_]c_int{ci(B)}, 1, .uint32)),
                .rows = try sc.keep(mlx.mlx_array_new_data(bp[B..].ptr, &[_]c_int{ci(B)}, 1, .uint32)),
                .sorted = blocked,
            });
            at += @intCast(B);
            off += take_n;
        }
    };
    const inv_a = try sc.keep(mlx.mlx_array_new_data(inv.ptr, &[_]c_int{ci(n)}, 1, .uint32));
    const x3 = try sc.reshape(x, &.{ ci(L), 1, ci(d) });
    const kk = try sc.u(@intCast(k));
    const parts = try a.alloc(A, calls.items.len);
    defer a.free(parts);
    for (calls.items, parts) |c, *o| {
        const e = &sl.banks[c.b].?;
        const xr = try sc.op2(mlx.mlx_floor_divide, c.pairs, kk);
        o.* = if (c.sorted)
            try sc.concat(&.{ try sortedBank(sc, x3, xr, &e.gate, c.rows), try sortedBank(sc, x3, xr, &e.up, c.rows) }, -1)
        else blk: {
            const xs = try sc.take(x3, xr, 0);
            break :blk try sc.concat(&.{ try gatherMm(sc, xs, &e.gate, none, c.rows, false), try gatherMm(sc, xs, &e.up, none, c.rows, false) }, -1);
        };
    }
    const y = try sc.take(try sc.concat(parts, 0), inv_a, 0); // [n, 1, 2 inter], the router's order
    const inter = dim(y, -1) / 2;
    const lim = try sc.keep(mlx.mlx_array_new_data(&[_]f32{m.cfg.dsv4_swiglu_limit}, &[_]c_int{1}, 1, .float32));
    const act = try flatKernel(sc, m.moe_act_kernel, &.{ try sc.reshape(y, &.{ ci(n), ci(2 * inter) }), try sc.reshape(wts, &.{ci(n)}), lim }, &.{ ci(n), 1, ci(inter) }, dt, n * inter, &.{.{ .name = "N", .v = ci(inter) }});
    for (calls.items, parts) |c, *o| {
        const e = &sl.banks[c.b].?;
        const xs = try sc.take(act, c.pairs, 0);
        o.* = if (c.sorted) try sortedBank(sc, xs, null, &e.down, c.rows) else try gatherMm(sc, xs, &e.down, none, c.rows, false);
    }
    const dn = try sc.take(try sc.concat(parts, 0), inv_a, 0);
    var ar = mlx.mlx_array_new();
    const ident = try sc.res(mlx.mlx_arange(&ar, 0, @floatFromInt(n), 1, .uint32, sc.s), &ar);
    return flatKernel(sc, m.moe_combine_kernel, &.{ try sc.reshape(dn, &.{ ci(n), ci(d) }), ident, try sc.astype(sh, dt) }, &.{ ci(L), ci(d) }, dt, L * d, &.{ .{ .name = "D", .v = ci(d) }, .{ .name = "K", .v = ci(k) } });
}

/// A prompt call that routes to more experts than one fetch serves (`Routed.decode_ids`): its distinct experts go in
/// groups of that width, each fetched and run as its own pairs through `slotPrefill`, one pair a row, and evaluated
/// before the next fetch recycles the transient rows. The pairs' rows then sum per token in f32 with `sh`.
fn slotWide(sc: *Scope, m: *const Dsv41Model, src: streamed.Routed, li: usize, x: A, idx: A, wts: A, sh: A) !A {
    const L = dim(x, 0);
    const k = dim(idx, 1);
    const d = dim(x, 1);
    const n = L * k;
    const dt = mlx.mlx_array_dtype(x);
    const a = sc.a;
    var host = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(host);
    try mlx.check(mlx.mlx_astype(&host, idx, .uint32, sc.s));
    try mlx.check(mlx.mlx_array_eval(host));
    const ids = (mlx.mlx_array_data_uint32(host) orelse return error.NoData)[0..n];
    const width = src.decode_ids;
    const group_of = try a.alloc(u32, m.cfg.num_experts);
    defer a.free(group_of);
    @memset(group_of, std.math.maxInt(u32));
    var groups: u32 = 0;
    var in_group: usize = 0;
    for (ids) |e| if (group_of[e] == std.math.maxInt(u32)) {
        if (in_group == width) {
            groups += 1;
            in_group = 0;
        }
        group_of[e] = groups;
        in_group += 1;
    };
    groups += 1;
    const order = try a.alloc(u32, n);
    defer a.free(order);
    const gid = try a.alloc(u32, n);
    defer a.free(gid);
    const toks = try a.alloc(u32, n);
    defer a.free(toks);
    const flat = try sc.reshape(wts, &.{ci(n)});
    const inv = try a.alloc(u32, n);
    defer a.free(inv);
    const ys = try a.alloc(A, groups);
    defer a.free(ys);
    var at: usize = 0;
    for (0..groups) |g| {
        const lo = at;
        for (ids, 0..) |e, i| if (group_of[e] == g) {
            order[at] = @intCast(i);
            gid[at] = e;
            toks[at] = @intCast(i / k);
            inv[i] = @intCast(at);
            at += 1;
        };
        const cnt = at - lo;
        const pairs = try sc.keep(mlx.mlx_array_new_data(order[lo..].ptr, &[_]c_int{ci(cnt)}, 1, .uint32));
        const rows = try sc.keep(mlx.mlx_array_new_data(toks[lo..].ptr, &[_]c_int{ci(cnt)}, 1, .uint32));
        const routes = try sc.keep(mlx.mlx_array_new_data(gid[lo..].ptr, &[_]c_int{ ci(cnt), 1 }, 2, .uint32));
        const sl = try fetchSlots(sc, m, src, li, routes);
        const y = try slotPrefill(sc, m, &sl, try sc.take(x, rows, 0), try sc.reshape(try sc.take(flat, pairs, 0), &.{ ci(cnt), 1 }), try sc.zeros(&.{ ci(cnt), ci(d) }, dt));
        try evalAll(&.{y});
        ys[g] = y;
    }
    const inv_a = try sc.keep(mlx.mlx_array_new_data(inv.ptr, &[_]c_int{ci(n)}, 1, .uint32));
    const rows_k = try sc.reshape(try sc.take(try sc.concat(ys, 0), inv_a, 0), &.{ ci(L), ci(k), ci(d) });
    return sc.astype(try sc.add(try sc.sum(try sc.astype(rows_k, .float32), 1, false), try sc.astype(sh, .float32)), dt);
}

/// A sorted gather of `b` for rows `idx` (one run per expert) on the NAX port where it serves the bank
/// (affine 2..8-bit, bf16 rows), else MLX's; `row_map` reads `x`'s rows in place instead of a `take`.
/// GGUF gate and up banks through one matrix-unit gather with the clipped SwiGLU and the routing weight fused:
/// `[n, 1, inter]`, null where it does not serve them.
fn ggufGateUp(sc: *Scope, m: *const Dsv41Model, e: *const Experts, x3: A, rows: A, sidx: A, w_sorted: A) !?A {
    if (e.gate.qp.mode != .gguf or e.up.qp.mode != .gguf) return null;
    const gi = gguf_kernels.infoOf(e.gate.w, e.gate.s) orelse return null;
    const ui = gguf_kernels.infoOf(e.up.w, e.up.s) orelse return null;
    const lim = try sc.keep(mlx.mlx_array_new_data(&[_]f32{m.cfg.dsv4_swiglu_limit}, &[_]c_int{1}, 1, .float32));
    const a = (try gguf_kernels.gatherNaxSwiGLU(gi, ui, try sc.take(x3, rows, 0), e.gate.w, e.up.w, sidx, w_sorted, lim, sc.s)) orelse return null;
    return try sc.reshape(try sc.keep(a), &.{ ci(dim(sidx, 0)), 1, ci(dim(e.gate.w, 1)) });
}

fn sortedBank(sc: *Scope, x: A, row_map: ?A, b: *const Bank, idx: A) !A {
    if (verify_qmm_nax.verifyQmmNaxAvailable() and b.s.ctx != null and (b.qp.mode == .affine or b.qp.mode.isFp4())) {
        const nax = if (row_map) |map|
            try gather_nax.sortedGatherMappedPrompt(x, map, b.w, b.s, b.b, idx, b.qp.bits, b.qp.group_size, b.qp.mode.isFp4(), true, sc.s)
        else
            try gather_nax.sortedGatherPrompt(x, b.w, b.s, b.b, idx, b.qp.bits, b.qp.group_size, b.qp.mode.isFp4(), true, sc.s);
        if (nax) |y| return sc.keep(y);
    }
    const xs = if (row_map) |map| try sc.take(x, map, 0) else x;
    return gatherMm(sc, xs, b, none, idx, true);
}

pub const Tmpl = struct { name: [*:0]const u8, v: c_int };

/// One thread an output element, 256 a threadgroup.
pub fn flatKernel(sc: *Scope, kern: mlx.mlx_fast_metal_kernel, ins: []const A, shape: []const c_int, dt: mlx.mlx_dtype, total: usize, tmpl: []const Tmpl) !A {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, shape.ptr, shape.len, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci((total + 255) / 256 * 256), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
    for (tmpl) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, t.name, t.v));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, sc.s));
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
}

/// The routed experts over `L` rows at once plus the shared expert `sh`, as `[L, d]` in `x`'s dtype:
/// the n = L k pairs sorted by expert so each bank streams once, gate+up and down as sorted gathers
/// (`sortedBank`), the SwiGLU x weight and the unsort + k-sum + shared add one kernel each.
pub fn moePrefill(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, x: A, idx: A, wts: A, sh: A) !A {
    const p = try moePrefillParts(sc, m, ly, x, idx, wts, sh);
    const L = dim(x, 0);
    const d = dim(x, 1);
    return flatKernel(sc, if (p.tok) try moeCombineTok() else m.moe_combine_kernel, &.{ p.dn, p.inv, p.sh }, &.{ ci(L), ci(d) }, mlx.mlx_array_dtype(x), L * d, &.{ .{ .name = "D", .v = ci(d) }, .{ .name = "K", .v = ci(dim(idx, 1)) } });
}

/// `moe_combine.metal` reading its down rows in pair order (`TOK`: `MoeParts.tok`), built on first use.
var moe_combine_tok: ?mlx.mlx_fast_metal_kernel = null;
pub fn moeCombineTok() !mlx.mlx_fast_metal_kernel {
    if (moe_combine_tok) |k| return k;
    const k = try buildKernel("dsv41_moe_combine_tok", &MOE_COMBINE_INS, &.{"out"}, MOE_COMBINE_SOURCE, "#define TOK 1\n");
    moe_combine_tok = k;
    return k;
}

/// What `moePrefill`'s combine reads: the down rows `[n, d]` in expert order, each pair's place in it `inv` `[n]`
/// (pair `l * k + j` at row `inv[l * k + j]`) and the shared expert `sh` in `x`'s dtype.
/// `tok` (`MLX_SERVE_DSV41_PF_DOWN_TOKORD`): `dn` is in pair order instead (pair `l * k + j` at row `l * k + j`), read
/// in place; `inv` then goes unread.
pub const MoeParts = struct { dn: A, inv: A, sh: A, tok: bool = false };

/// `moePrefill` up to its combine.
pub fn moePrefillParts(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, x: A, idx: A, wts: A, sh: A) !MoeParts {
    const L = dim(x, 0);
    const k = dim(idx, 1);
    const d = dim(x, 1);
    const n = L * k;
    const e = &ly.experts;
    const dt = mlx.mlx_array_dtype(x);
    const flat = try sc.reshape(try sc.astype(idx, .uint32), &.{ci(n)});
    // The pack's expert count is the down bank's: every layout stacks its experts on axis 0 (a tensor rank holds half of
    // every expert), and a caller that builds the banks alone leaves the router's `gate_w` unset.
    const pack_on = lev.onUnlessZero(.PF_MOE_EPI) and e.down.w.ctx != null;
    const fast = pack_on and pfroute.on();
    const sp = (if (fast) try pfroute.packFast(sc, flat, try sc.reshape(wts, &.{ci(n)}), k, dim(e.down.w, 0), false) else null) orelse
        (if (pack_on) try pfroute.pack(sc, flat, try sc.reshape(wts, &.{ci(n)}), k, dim(e.down.w, 0)) else null) orelse blk: {
        var oo = mlx.mlx_array_new();
        const order = try sc.res(mlx.mlx_argsort_axis(&oo, flat, 0, sc.s), &oo);
        var oi = mlx.mlx_array_new();
        break :blk pfroute.Sorted{
            .inv = try sc.res(mlx.mlx_argsort_axis(&oi, order, 0, sc.s), &oi),
            .rows = try sc.op2(mlx.mlx_floor_divide, order, try sc.u(@intCast(k))),
            .sidx = try sc.take(flat, order, 0),
            .w = try sc.take(try sc.reshape(wts, &.{ci(n)}), order, 0),
        };
    };
    const inv = sp.inv;
    const rows = sp.rows;
    const sidx = sp.sidx;
    const x3 = try sc.reshape(x, &.{ ci(L), 1, ci(d) });
    const w_sorted = sp.w;
    if (env.get(.DSV41_ROUTE_DUMP)) |path| if (env.on(.DSV41_ROUTE_DUMP_WIDE) or n < 4 * dim(e.down.w, 0)) try dumpRoute(sc, path, L, k, dim(e.down.w, 0), sidx, rows);
    // The paired gate/up (`mpair.act`, the one owner): the routing weight rides the paired kernel's epilogue.
    const act = if (try mpair.act(sc, m, e, x3, rows, sidx, w_sorted)) |a| a else blk: {
        if (try ggufGateUp(sc, m, e, x3, rows, sidx, w_sorted)) |a| break :blk a;
        var y = if (e.gu) |*gu| try sortedBank(sc, x3, rows, gu, sidx) else try sc.concat(&.{ try sortedBank(sc, x3, rows, &e.gate, sidx), try sortedBank(sc, x3, rows, &e.up, sidx) }, -1); // [n, 1, 2 inter]
        const inter = dim(y, -1) / 2;
        if (e.scale[0] != null) y = try sc.concat(&.{ try expertScaled(sc, try sc.slice(y, -1, 0, inter), e.scale[0], sidx), try expertScaled(sc, try sc.slice(y, -1, inter, 2 * inter), e.scale[1], sidx) }, -1);
        const lim = try sc.keep(mlx.mlx_array_new_data(&[_]f32{m.cfg.dsv4_swiglu_limit}, &[_]c_int{1}, 1, .float32));
        break :blk try flatKernel(sc, m.moe_act_kernel, &.{ try sc.reshape(y, &.{ ci(n), ci(2 * inter) }), w_sorted, lim }, &.{ ci(n), 1, ci(inter) }, dt, n * inter, &.{.{ .name = "N", .v = ci(inter) }});
    };
    // MLX_SERVE_DSV41_PF_DOWN_TOKORD: the staged down writes each row to its pair's slot, so the combine reads in place.
    if (fp4gemm.on() and lev.onUnlessZero(.PF_DOWN_TOKORD)) if (try fp4gemm.downTok(sc, &e.down, act, sidx, rows, flat, k)) |tokdn| {
        return .{ .dn = try sc.reshape(tokdn, &.{ ci(n), ci(d) }), .inv = inv, .sh = try sc.astype(sh, dt), .tok = true };
    };
    const dn = (if (fp4gemm.on()) try fp4gemm.down(sc, &e.down, act, sidx) else null) orelse try sortedBank(sc, act, null, &e.down, sidx); // [n, 1, d]
    return .{ .dn = try sc.reshape(dn, &.{ ci(n), ci(d) }), .inv = inv, .sh = try sc.astype(sh, dt) };
}

/// `DSV41_ROUTE_DUMP` (diag): a call's sorted routing appended to the named file, one record a call: u32 rows, picks
/// a row, experts, pairs, then the pairs' experts (sorted) and their rows, u32 each.
fn dumpRoute(sc: *Scope, path: [*:0]const u8, L: usize, k: usize, E: usize, sidx: A, rows: A) !void {
    const ids = try sc.astype(sidx, .uint32);
    const rs = try sc.astype(rows, .uint32);
    try evalAll(&.{ ids, rs });
    const n = L * k;
    const di = mlx.mlx_array_data_uint32(ids) orelse return;
    const dr = mlx.mlx_array_data_uint32(rs) orelse return;
    const f = std.c.fopen(path, "ab") orelse return;
    defer _ = std.c.fclose(f);
    const hdr = [4]u32{ @intCast(L), @intCast(k), @intCast(E), @intCast(n) };
    _ = std.c.fwrite(@ptrCast(&hdr), 4, 4, f);
    _ = std.c.fwrite(@ptrCast(di), 4, n, f);
    _ = std.c.fwrite(@ptrCast(dr), 4, n, f);
}

/// `DSV41_TRUNK_DUMP` (diag): the wide prompt layer whose trunk inputs are written, set by `wideLayer`.
var trunk_dump_li: ?usize = null;
/// The layers `DSV41_TRUNK_DUMP` writes: an early, a middle and a late encoder layer.
pub const trunk_dump_layers = [_]usize{ 3, 10, 17 };

/// `DSV41_TRUNK_DUMP` (diag): input `x` `[L, K]` of trunk projection `name` in wide layer `trunk_dump_li` (a pass of
/// 4,096 rows or more), every `stride`-th row (at most 1,024 rows), written raw to `<dir>/L<layer>_<name>.bin`: u32 rows, u32 columns, then the
/// rows' bf16 words. The PF_INT8=3 quality test reads them.
fn trunkDump(sc: *Scope, name: []const u8, x: A) !void {
    const li = trunk_dump_li orelse return;
    const dir = env.get(.DSV41_TRUNK_DUMP) orelse return;
    if (mlx.mlx_array_ndim(x) != 2 or dim(x, 0) < 4096) return;
    const L = dim(x, 0);
    const K = dim(x, 1);
    const stride = (L + 1023) / 1024;
    var v = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v);
    try mlx.check(mlx.mlx_slice(&v, x, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ ci(L), ci(K) }, 2, &[_]c_int{ ci(stride), 1 }, 2, sc.s));
    const xb = try sc.astype(v, .bfloat16);
    var cb = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cb);
    try mlx.check(mlx.mlx_contiguous(&cb, xb, false, sc.s));
    try mlx.check(mlx.mlx_array_eval(cb));
    const n = dim(cb, 0);
    const d = mlx.mlx_array_data_bfloat16(cb) orelse return;
    var buf: [1024]u8 = undefined;
    const path = try std.fmt.bufPrintSentinel(&buf, "{s}/L{d}_{s}.bin", .{ std.mem.sliceTo(dir, 0), li, name }, 0);
    const f = std.c.fopen(path.ptr, "wb") orelse return;
    defer _ = std.c.fclose(f);
    const hdr = [2]u32{ @intCast(n), @intCast(K) };
    _ = std.c.fwrite(@ptrCast(&hdr), 4, 2, f);
    _ = std.c.fwrite(@ptrCast(d), 2, n * K, f);
    log.info("[dsv41] DSV41_TRUNK_DUMP: layer {d} {s} {d} of {d} rows x {d}\n", .{ li, name, n, L, K });
}

pub const Routes = struct { idx: A, wts: A };
/// `MLX_SERVE_DSV41_PF_ROUTER_BF16`'s sum at `rows` x `e` experts x `k`: only where today's chain runs MLX's regular
/// kernel (`gate_gemm.router`, one running sum over K), the single sum: today's words. Where MLX splits K (fewer rows,
/// the narrow calls) null: today's path (the single sum there is farther from float64 than MLX's split, the wide test's
/// planted control).
pub fn routerSum(rows: usize, e: usize, k: usize) ?ggemm.Sum {
    if (ggemm.mlxRegular(@intCast(rows), @intCast(e), @intCast(k))) return .single;
    return if (router_sum_plant) .single else null;
}
/// The router float64 test's planted control: the single sum at the split-K widths too.
pub var router_sum_plant = false;
var router_bf16_logged = std.atomic.Value(bool).init(false);
/// `MLX_SERVE_DSV41_PF_ROUTER_BF16`'s calls served (the tests' engagement count).
pub var router_bf16_count = std.atomic.Value(usize).init(0);
/// `MLX_SERVE_DSV41_PF_ROUTER_BF16`'s planted bug (its test): the logits negated.
pub var router_bf16_plant = false;

/// sqrt-softplus scores; the bias picks the top-k, the unbiased scores
/// (normalized, times the routed scale) weigh them.
/// f32 router logits `x @ gate_w^T`: the GEMV kernel at decode width, one f32 matmul once the rows are many.
pub fn gateLogits(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, x: A) !A {
    const L = dim(x, 0);
    const E = dim(ly.gate_w, 0);
    if (L > region_rows) {
        // MLX_SERVE_DSV41_PF_ROUTER_BF16: x and gate_w both bf16, the MMA in bf16 (exact products; `routerSum`).
        if (lev.onUnlessZero(.PF_ROUTER_BF16)) if (routerSum(L, E, dim(x, 1))) |sum| if (try ggemm.bf16F32(sc.s, x, ly.gate_w, device.naxAvailable(), sum)) |y| {
            if (!router_bf16_logged.swap(true, .monotonic)) log.info(lev.line(.PF_ROUTER_BF16) ++ " ({d} rows)\n", .{L});
            _ = router_bf16_count.fetchAdd(1, .monotonic);
            if (router_bf16_plant) return sc.mul(try sc.keep(y), try sc.f(-1));
            return sc.keep(y);
        };
        // the chain as one launch where MLX runs its regular NAX kernel (the same words).
        if (try ggemm.router(sc.s, x, ly.gate_w, device.naxAvailable())) |y| return sc.keep(y);
        const w = try sc.astype(ly.gate_w, .float32);
        return try sc.matmul(try sc.astype(x, .float32), try sc.transpose(w, &.{ 1, 0 }));
    }
    const sgs: usize = 8;
    var lo = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(lo);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(E) }, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci((E + sgs - 1) / sgs * 32), ci(sgs * L), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, ci(sgs), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SGS", ci(sgs)));
    const iv = mlx.mlx_vector_array_new_data(&[_]A{ x, ly.gate_w }, 2);
    defer _ = mlx.mlx_vector_array_free(iv);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&lo, m.gate_kernel, iv, cfg, sc.s));
    var logits = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&logits, lo, 0), &logits);
}

/// `img` (`[L]` bool, or none) names the rows inside an image span, which pick their experts by `gate_bias_vl`.
pub fn route(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, x: A, img: A) !Routes {
    return routeFrom(sc, m, ly, try gateLogits(sc, m, ly, x), img);
}
/// `route` from the gate's logits `[L, E]` f32.
pub fn routeFrom(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, logits: A, img: A) !Routes {
    const L = dim(logits, 0);
    const E = dim(ly.gate_w, 0);
    const K = ly.top_k;
    const bias = if (img.ctx != null and ly.gate_bias_vl != null) try sc.where(try sc.expand(img, -1), ly.gate_bias_vl.?, ly.gate_bias) else ly.gate_bias;
    const scal = try sc.keep(mlx.mlx_array_new_data(&[_]f32{m.cfg.router_scaling_factor}, &[_]c_int{1}, 1, .float32));
    const norm = m.cfg.moe_route_norm and K > 1;
    // MLX_SERVE_DSV41_PF_ROUTE_PACK: a prompt's top-6 on a simdgroup a row with `routeScaled`'s down scale
    // (route.metal's words, then the same product).
    if (pfroute.on()) if (try pfroute.routeRows(sc, logits, bias, scal, ly.experts.scale[2], K, norm, false)) |o| {
        if (route_tap) |t| try t.ids.append(t.gpa, sc.out(o[0]));
        return .{ .idx = o[0], .wts = o[1] };
    };
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(K) }, 2, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(K) }, 2, .float32));
    const tg = (E + 31) / 32 * 32;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(tg), ci(L), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(tg), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", ci(K)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "NORM", norm));
    const iv = mlx.mlx_vector_array_new_data(&[_]A{ logits, bias, scal }, 3);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, m.route_kernel, iv, cfg, sc.s));
    var idx = mlx.mlx_array_new();
    var wts = mlx.mlx_array_new();
    const r: Routes = .{ .idx = try sc.res(mlx.mlx_vector_array_get(&idx, ov, 0), &idx), .wts = try sc.res(mlx.mlx_vector_array_get(&wts, ov, 1), &wts) };
    if (route_tap) |t| try t.ids.append(t.gpa, sc.out(r.idx));
    return .{ .idx = r.idx, .wts = try routeScaled(sc, ly, r.idx, r.wts) };
}

/// A test's record of every route's expert ids `[L, k]` in call order (caller frees), so `prompt/wide_test.zig` can
/// count the rows whose top-k a reordered sum flipped.
pub const RouteTap = struct { gpa: std.mem.Allocator, ids: std.ArrayList(A) = .empty };
pub var route_tap: ?*RouteTap = null;

/// The routed sum `y` (f32) plus the shared expert.
pub fn withShared(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, x: A, y: A) !A {
    const sy = try shared(sc, m, ly, x);
    return addShared(sc, m, y, sy);
}

pub fn shared(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, x: A) !A {
    // A prompt's rows take the routed experts' activation kernel (weight 1): one pass, not the f32 op chain's five.
    if (ly.shared_gu) |*gu| if (dim(x, 0) > region_rows and mlx.streamIsGpu(sc.s)) {
        const y = (try pfint8.trunk(sc, m, ly, .shared_gu, x, "shared gate+up")) orelse try gu.apply(sc, x);
        const L = dim(y, 0);
        const n = dim(y, -1) / 2;
        const lim = try sc.keep(mlx.mlx_array_new_data(&[_]f32{m.cfg.dsv4_swiglu_limit}, &[_]c_int{1}, 1, .float32));
        const act = try flatKernel(sc, m.moe_act_kernel, &.{ y, try sc.ones(&.{ci(L)}, .float32), lim }, &.{ ci(L), ci(n) }, m.act, L * n, &.{.{ .name = "N", .v = ci(n) }});
        try trunkDump(sc, "shared_in", x);
        try trunkDump(sc, "shared_down_in", act);
        return (try pfint8.trunk(sc, m, ly, .shared_down, act, "shared down")) orelse ly.shared[2].apply(sc, act);
    };
    // An outside plugin's shared expert in one dispatch where it takes the call.
    if (ly.shared_gu == null) if (ly.shared[0].ext) |*w1| if (ly.shared[1].ext) |*w3| if (ly.shared[2].ext) |*w2| if (try outside.denseSwiglu(w1, w3, w2, x, @intFromFloat(m.cfg.dsv4_swiglu_limit), sc.s)) |fy| {
        return sc.keep(fy);
    };
    const g, const u = if (ly.shared_gu) |*gu| blk: {
        const y = try gu.apply(sc, x);
        const n = dim(y, -1) / 2;
        break :blk .{ try sc.slice(y, -1, 0, n), try sc.slice(y, -1, n, 2 * n) };
    } else .{ try ly.shared[0].apply(sc, x), try ly.shared[1].apply(sc, x) };
    const sh = try clampedSwiglu(sc, g, u, m.cfg.dsv4_swiglu_limit);
    return ly.shared[2].apply(sc, try sc.astype(sh, m.act));
}

pub fn addShared(sc: *Scope, m: *const Dsv41Model, y: A, sy: A) !A {
    return sc.astype(try sc.add(y, try sc.astype(sy, .float32)), m.act);
}

pub fn moe(sc: *Scope, m: *const Dsv41Model, li: usize, x: A, img: A) !A {
    const ly = &m.layers[li];
    const r = try route(sc, m, ly, x, img);
    // The DSpark stages' experts stay resident.
    if (li < m.n_layers) if (m.streamed) |src| {
        // A wide call's routed sum and the shared expert in one combine (the same f32 words).
        if (src.math == .source and dim(r.idx, 0) * dim(r.idx, 1) > src.decode_ids) if (src.source_shared) |f| {
            const sy = try shared(sc, m, ly, x);
            const y = try sc.keep(try f(src.ctx, @intCast(li), x, r.idx, r.wts, try sc.astype(sy, .float32)).get());
            return sc.astype(y, m.act);
        };
        if (src.math == .source) return withShared(sc, m, ly, x, try sc.keep(try src.math.source(src.ctx, @intCast(li), x, r.idx, r.wts).get()));
        if (dim(r.idx, 0) * dim(r.idx, 1) > src.decode_ids) return slotWide(sc, m, src, li, x, r.idx, r.wts, try shared(sc, m, ly, x));
        const sl = try fetchSlots(sc, m, src, li, r.idx);
        if (dim(x, 0) > region_rows) return slotPrefill(sc, m, &sl, x, r.wts, try shared(sc, m, ly, x));
        return withShared(sc, m, ly, x, try rowSum(sc, try slotRows(sc, m, &sl, x, r.wts, null)));
    };
    if (ly.experts.ext) |*e| return withShared(sc, m, ly, x, try routedOutside(sc, m, e, x, r.idx, r.wts));
    const y = try moePartial(sc, m, ly, x, r.idx, r.wts);
    return if (li < m.n_layers or m.draft_shard) tpSum(sc, m, y) else sc.astype(y, m.act);
}

/// How a tensor group's sums carry their parts: `auto` keeps a pair's rule and sums past a pair in the activation dtype
/// (JACCL accumulates in f32 and rounds once); `bf16` does so at any size; `f32` sums a wider part wider past a pair.
pub const TpSumMode = enum(u8) { auto, bf16, f32 };

/// Rank 0's `DSV41_TP_SUM`; its plan carries the mode to the workers, so every rank hands the collective one dtype.
/// A value it does not know refuses the load, as a worker refuses a mode it does not know.
pub fn tpSumWanted() !TpSumMode {
    return tpSumFrom(env.get(.DSV41_TP_SUM));
}

fn tpSumFrom(v: ?[*:0]const u8) !TpSumMode {
    const raw = std.mem.span(v orelse return .auto);
    return std.meta.stringToEnum(TpSumMode, raw) orelse {
        log.err("deepseek_v41: DSV41_TP_SUM={s} is not a mode (auto, bf16, f32)\n", .{raw});
        return error.DsvTpSumUnknown;
    };
}

/// `x` summed over the tensor-parallel ranks (itself unsplit), in `m.act`: f32 at decode width, so the sum rounds once,
/// unless `m.tp_sum` sums it as it is.
pub fn tpSum(sc: *Scope, m: *const Dsv41Model, x: A) !A {
    if (m.tp == null) return sc.astype(x, m.act);
    const sum = clusterHooks().tp_sum orelse return error.DsvTpNotJoined;
    // Two ranks' bf16 parts sum as they are: one rounding of their f32 sum, as the cast back makes (JACCL rounds on the
    // CPU, so a tie can land apart). A wider part sums wider at decode width.
    const pair_rule = mlx.mlx_array_dtype(x) == m.act and m.tp.?.size == 2;
    const as_is = switch (m.tp_sum) {
        .bf16 => true,
        .auto => pair_rule or m.tp.?.size > 2,
        .f32 => pair_rule,
    };
    const part = if (as_is or dim(x, 0) > region_rows) try sc.astype(x, m.act) else try sc.astype(x, .float32);
    return sc.astype(try sc.keep(try sum(part)), m.act);
}

/// The routed and shared experts this process holds over routed rows: the whole MoE, or one rank's slice of it. f32
/// at decode width, so the ranks' sum rounds once; the activation dtype past it.
fn moePartial(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, x: A, idx: A, wts: A) !A {
    if (dim(x, 0) > region_rows) return moePrefill(sc, m, ly, x, idx, wts, try shared(sc, m, ly, x));
    return sc.add(try routed(sc, m, ly, x, idx, wts), try sc.astype(try shared(sc, m, ly, x), .float32));
}

/// Layer `li`'s experts this rank holds over `x` routed by `idx` / `wts` (caller frees).
pub fn moeShare(m: *Dsv41Model, gpa: std.mem.Allocator, li: usize, x: A, idx: A, wts: A) !A {
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    return sc.out(try moePartial(&sc, m, &m.layers[li], x, idx, wts));
}

/// `moe` for a replaying chunk's last decoder layer, whose output rows
/// nothing but the logits read (the last row): the router and the shared expert over every row as `moe` runs them, the
/// joinless routed call over the last row only (`source_shared` runs it on a wide call's waves and combine), its row put
/// back as the last of `moe`'s output (the other rows zero). `moe` itself where its joinless wide call would not run.
fn moeLast(sc: *Scope, m: *const Dsv41Model, li: usize, x: A, img: A) !A {
    const ly = &m.layers[li];
    const src = m.streamed orelse return moe(sc, m, li, x, img);
    const f = src.source_shared orelse return moe(sc, m, li, x, img);
    const n = dim(x, 0);
    if (li >= m.n_layers or src.math != .source or n < 2 or n * ly.top_k <= src.decode_ids) return moe(sc, m, li, x, img);
    const r = try route(sc, m, ly, x, img);
    const sy = try shared(sc, m, ly, x);
    const sy32 = try sc.astype(sy, .float32);
    const last = try sc.ints(&.{@intCast(n - 1)}, &.{1});
    const one = try sc.keep(try f(src.ctx, @intCast(li), try sc.take(x, last, 0), try sc.take(r.idx, last, 0), try sc.take(r.wts, last, 0), try sc.take(sy32, last, 0)).get());
    const rest = try sc.zeros(&.{ ci(n - 1), ci(dim(one, 1)) }, mlx.mlx_array_dtype(one));
    return sc.astype(try sc.concat(&.{ rest, one }, 0), m.act);
}
/// a wide call's `moe` and `hcExpand` of `x1` with `sf` as one source
/// call (`source_expand`: the joinless combine and the hc expand in one kernel, the same words), the new streams; null
/// where the source does not offer it or the call is not a joinless wide one (the caller runs the two).
/// `early` (wide_early.zig): the next layer's predicted routes (none: no prediction) and this layer's
/// attention state, committed behind the call's routes.
/// `into`: `x1` is the published x1 region over every row of the chunk; the new streams are written over the region in
/// place (the kernel's write-into twin) and returned as its published alias.
fn moeExpand(sc: *Scope, m: *const Dsv41Model, li: usize, x: A, img: A, x1: A, sf: *const Split, early: Early, into: bool) !?A {
    if (li >= m.n_layers) return null;
    const src = m.streamed orelse return null;
    const f = src.source_expand orelse return null;
    const ly = &m.layers[li];
    if (src.math != .source or dim(x, 0) * ly.top_k <= src.decode_ids) return null;
    if (mlx.mlx_array_dtype(sf.post) != .float32 or mlx.mlx_array_dtype(sf.comb) != .float32) return null;
    const r = try route(sc, m, ly, x, img);
    const sy = try shared(sc, m, ly, x);
    // The routes, the prediction, then the shared expert and the attention state committed before the call (its barrier
    // waits on the routes only).
    const idx = try commitEarly(sc, r.idx, sy, early);
    const pc = try sc.concat(&.{ sf.post, try sc.reshape(sf.comb, &.{ ci(dim(sf.comb, 0)), -1 }) }, 1);
    if (into) if (src.source_expand_into) |fi| {
        // The twin's one-word carrier, the region then published as the layer's streams.
        const got = try sc.keep(try fi(src.ctx, @intCast(li), x, idx, r.wts, sy, x1, pc).get());
        try sx1.ps().x1.wrote(got);
        return try sc.keep(try sx1.ps().x1.publish(sc.s));
    };
    return try sc.keep(try f(src.ctx, @intCast(li), x, idx, r.wts, sy, x1, pc).get());
}
/// What a wide call's MoE does not read (wide_early.zig).
const Early = struct { next: A = none, ls: ?*const LState = null };
/// The call's routes `idx` cast to the int32 ids the streamer reads (the cast it makes of them, made here) and
/// committed; then `early.next` (the next layer's predicted routes, for next-layer staging) and last the shared expert
/// `sy` with the layer's attention state `early.ls`, each evaluation its own commit, none waited for. The routing
/// barrier waits on the first; the GPU runs the others during its host work and the call's first read wait. Returns the
/// ids for the call.
fn commitEarly(sc: *Scope, idx: A, sy: A, early: Early) !A {
    const ids = try sc.astype(idx, .int32);
    try asyncEvalAll(&.{ids});
    if (early.next.ctx != null) try asyncEvalAll(&.{early.next});
    var tail: [6]A = undefined;
    var n: usize = 0;
    tail[n] = sy;
    n += 1;
    if (early.ls) |ls| {
        tail[n] = ls.win.buf;
        n += 1;
        if (ls.comp) |rw| if (rw.buf.ctx != null) {
            tail[n] = rw.buf;
            n += 1;
        };
        if (ls.idx_k) |rw| if (rw.buf.ctx != null) {
            tail[n] = rw.buf;
            n += 1;
        };
        if (ls.pend_kv.ctx != null) {
            tail[n] = ls.pend_kv;
            n += 1;
        }
        if (ls.pend_gate.ctx != null) {
            tail[n] = ls.pend_gate;
            n += 1;
        }
    }
    try asyncEvalAll(tail[0..n]);
    return ids;
}
/// An outside plugin's resident banks' routed sum `[L, d]` f32, with the pack's SwiGLU clamp.
fn routedOutside(sc: *Scope, m: *const Dsv41Model, e: *const [3]outside.Weight, x: A, idx: A, wts: A) !A {
    const L = dim(x, 0);
    const k = dim(idx, 1);
    const d = dim(x, 1);
    const limit = m.cfg.dsv4_swiglu_limit;
    if (limit < 1 or limit > 128 or limit != @floor(limit)) return error.Dsv41OutsideClamp;
    const x3 = try sc.reshape(x, &.{ 1, ci(L), ci(d) });
    const inds = try sc.reshape(try sc.astype(idx, .uint32), &.{ 1, ci(L), ci(k) });
    const y = try sc.keep(try outside.swiglu(&e[0], &e[1], &e[2], x3, inds, try sc.reshape(wts, &.{ 1, ci(L), ci(k) }), @intFromFloat(limit), sc.s));
    return sc.astype(try sc.reshape(y, &.{ ci(L), ci(d) }), .float32);
}
// ── Engram ──────────────────────────────────────────────────────────────

/// The gated write of the n-gram rows into the stream `[L, hc, dim]`: `wkv`
/// turns the rows into one key per copy plus a shared value, and the gate is
/// sigmoid of the signed sqrt of a per-copy normalized stream-key dot.
/// Under an ablation the value loses the pass's direction first (`abl.ablateValue`).
pub fn engramApply(sc: *Scope, m: *const Dsv41Model, e: *const EngramLayer, x: A, rows: A) !A {
    const kv = try abl.ablateValue(sc, m, try engramWkv(sc, e, try sc.astype(rows, m.act)));
    if (mlx.streamIsGpu(sc.s)) return engramGate(sc, m, e.qk, x, kv);
    return engramGateOps(sc, m, e.qk, x, kv);
}

/// `engramApply` of the stream `x` `[L, hc, dim]` from its gathered rows, on the owner's kernel `k`
/// (`decode/plan.zig`): `rows` over all of them, else each row as MLX's one-row chain projects it.
pub fn engramWrite(sc: *Scope, m: *const Dsv41Model, e: *const EngramLayer, x: A, rows: A, k: dkern.plan.Kernel) !A {
    if (k != .rows and dim(x, 0) > 1) return engramRows(sc, m, e, x, rows);
    return engramApply(sc, m, e, x, rows);
}

/// `engramApply` over each row on its own, as a plain step on MLX's chain projects it (`Kernel.one_row`).
fn engramRows(sc: *Scope, m: *const Dsv41Model, e: *const EngramLayer, x: A, rows: A) !A {
    const L = dim(x, 0);
    var ys: [dkern.max_rows]A = undefined;
    if (L > ys.len) return error.Dsv41ExactWidth;
    // The projection over all the rows on the one-row kernel, the gate a row at a time; else the whole row alone.
    // The fast path hands `kv` straight to the gate, skipping the `abl.ablateValue` on its value slice that
    // `engramApply` runs: under an ablation each row takes that path instead.
    const kv = if (m.ablation == null and mlx.streamIsGpu(sc.s)) try rowQmv(sc, &e.wkv, try sc.astype(rows, m.act)) else null;
    for (0..L) |l| ys[l] = if (kv) |k|
        try engramGate(sc, m, e.qk, try sc.slice(x, 0, l, l + 1), try sc.slice(k, 0, l, l + 1))
    else
        try engramApply(sc, m, e, try sc.slice(x, 0, l, l + 1), try sc.slice(rows, 0, l, l + 1));
    return sc.concat(ys[0..L], 0);
}

/// the widest Engram wkv call the gemv twin takes (a decode lane's verify; the decode-width
/// regions run to 16 rows).
const engram_twin_rows: usize = 16;
/// an Engram layer's `wkv`, a plain half-type linear (bf16 [L, 6144] x [25600, 6144]^T on
/// DeepSeek-V4.1-Flash), over 2 to `engram_twin_rows` rows on the batched gemv twin (gemv_twin.zig), each row MLX's
/// M=1 words, so a row's keys and value are its one-row words at any verify width (MLX itself: gemv for one row,
/// gemv_wide for 2..15, its GEMM past them; a verify's rows would round apart from the same rows decoded one at a time).
/// One row (MLX's gemv: the same words), a wider call and a call the twin declines keep `wkv.apply`.
pub fn engramWkv(sc: *Scope, e: *const EngramLayer, x: A) !A {
    const l = &e.wkv;
    const rows = dim(x, 0);
    if (l.ext == null and l.s.ctx == null and rows >= 2 and rows <= engram_twin_rows) {
        if (try gtwin.linear(sc.s, x, l.w)) |y| return try sc.keep(y);
    }
    return l.apply(sc, x);
}
/// `engramApply` after `wkv` as the op chain.
pub fn engramGateOps(sc: *Scope, m: *const Dsv41Model, qk: A, x: A, kv: A) !A {
    const c = &m.cfg;
    const L = dim(x, 0);
    const hc = c.dsv4_hc_mult;
    const d = c.hidden_size;
    const key = try sc.reshape(try sc.astype(try sc.slice(kv, -1, 0, hc * d), .float32), &.{ ci(L), ci(hc), ci(d) });
    const value = try sc.astype(try sc.slice(kv, -1, hc * d, (hc + 1) * d), .float32);
    const h = try sc.astype(x, .float32);
    const eps = try sc.f(c.rms_norm_eps);
    const rs_h = try sc.op1(mlx.mlx_rsqrt, try sc.add(try sc.mean(try sc.op1(mlx.mlx_square, h), -1, false), eps));
    const rs_k = try sc.op1(mlx.mlx_rsqrt, try sc.add(try sc.mean(try sc.op1(mlx.mlx_square, key), -1, false), eps));
    const dot = try sc.mul(try sc.mul(try sc.sum(try sc.mul(try sc.mul(h, qk), key), -1, false), try sc.mul(rs_h, rs_k)), try sc.f(1.0 / @sqrt(@as(f32, @floatFromInt(d)))));
    const mag = try sc.op1(mlx.mlx_sqrt, try sc.op2(mlx.mlx_maximum, try sc.op1(mlx.mlx_abs, dot), try sc.f(1e-6)));
    const gate = try sc.sigmoid(try sc.where(try sc.op2(mlx.mlx_less, dot, try sc.f(0)), try sc.op1(mlx.mlx_negative, mag), mag));
    const out = try sc.add(h, try sc.mul(try sc.expand(gate, -1), try sc.expand(value, 1)));
    return sc.astype(out, mlx.mlx_array_dtype(x));
}

/// `engramGateOps` as one kernel (`ENGRAM_SOURCE`), a threadgroup a (row, copy).
pub fn engramGate(sc: *Scope, m: *const Dsv41Model, qk: A, x: A, kv: A) !A {
    const c = &m.cfg;
    const d = c.hidden_size;
    const tg = mlxRowReduceThreads(d);
    const cst_v = [_]f32{ @floatCast(1.0 / @as(f64, @floatFromInt(d))), c.rms_norm_eps, 1.0 / @sqrt(@as(f32, @floatFromInt(d))) };
    const cst = try sc.keep(mlx.mlx_array_new_data(&cst_v, &[_]c_int{cst_v.len}, 1, .float32));
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const sh = mlx.getShape(x);
    const dt = mlx.mlx_array_dtype(x);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, sh.ptr, sh.len, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(tg), ci(c.dsv4_hc_mult), ci(dim(x, 0))));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(tg), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "OT", dt));
    const iv = mlx.mlx_vector_array_new_data(&[_]A{ x, kv, qk, cst }, 4);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, m.engram_kernel, iv, cfg, sc.s));
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
}

/// The threads MLX's sum gives a contiguous row of `n` floats (`threadgroup_size_from_row_size`);
/// at 64 or fewer one thread adds the row in order (`row_reduce_small`).
fn mlxRowReduceThreads(n: usize) usize {
    if (n <= 64) return 1;
    if (n <= 512) return 32;
    if (n <= 1024) return 128;
    return @min(1024, ((n + 3) / 4 + 31) / 32 * 32);
}

/// `engramGateOps` for one (row l, copy j) of the stream `x` [L, hc, D], `kv` the `wkv` rows
/// [L, (hc + 1) * D]: the three row sums in MLX's order (`mlxRowReduceThreads`: each thread its
/// 4-wide blocks then its tail, simd sums, then the simdgroup partials), then every op of the
/// chain in its order, uncontracted, so the bits are the chain's. cst = {1 / D, eps, 1 / sqrt(D)}.
pub const ENGRAM_SOURCE = kernelSource("plugins/deepseek_v41/kernels/engram.metal");

pub const ENGRAM_INS = [_][*:0]const u8{ "x", "kv", "qk", "cst" };

// ── the forward ──────────────────────────────────────────────────────────

/// `replay`: no logits. The rows rebuild their layers' windows with the band stopped at the chunk's first row; no
/// compressor runs, so the global rows and index keys stay as they are (`rewind`).
/// `encode`: no logits. A prompt chunk the same call continues with one that replays (`extendCold`): the encoder's
/// layers and the decoder's global rows, without the decoder's replay, whose windows the next chunk never reads.
pub const Want = enum { last, all, replay, encode };

/// One block over one span: the staggered hyper-connections around
/// attention and the MoE. Returns the new stream; `pre` becomes the FFN's
/// mix, which the next layer's attention collapses with.
pub fn block(sc: *Scope, m: *Dsv41Model, st: *State, li: usize, x: A, pre: *A, p0: usize, sh: *Shared) !A {
    if (sh.floor == null and sh.img.ctx == null and m.streamed == null and li < m.regions.len and dim(x, 0) <= dkern.max_rows and compiledAt(m, dim(x, 0)))
        if (try blockFused(sc, m, st, li, x, pre, p0, sh)) |y| return y;
    exactMissAt(m, li, .in_proj, st.verify != null, dim(x, 0));
    if (sh.floor == null and sh.img.ctx == null and li < m.regions.len and compiledAt(m, dim(x, 0)) and fetchServes(m, dim(x, 0))) {
        var a: [4]A = undefined; // the attention's pre, post, comb; its input
        try runRegion(sc, m, li, .attn_in, &.{ x, pre.* }, &a);
        const ao = try abl.ablate(sc, m, try attention(sc, m, st, li, a[3], p0, sh, null));
        if (m.streamed) |src| {
            var p: [7]A = undefined; // the new stream, the FFN's pre, post, comb, normed input, routes, weights
            try runRegion(sc, m, li, .ffn_pre, &.{ x, ao, a[0], a[1], a[2] }, &p);
            // the shared expert built first (the source commits it behind the routed call's waves), the
            // call's joined rows, the shared rows and the hc expand in TAIL_FUSE's kernel: the new stream, the words of the
            // source's sum and `ffn_post_shared`.
            // The fused tail serves a decode-phase call alone (`promptPhase`: a 9-16 row prompt routes more ids).
            const decode_call = dim(p[5], 0) * dim(p[5], 1) <= src.decode_ids;
            if (src.math == .source and decode_call and mlx.mlx_array_dtype(p[2]) == .float32 and mlx.mlx_array_dtype(p[3]) == .float32) if (src.source_decode_expand) |fx| {
                var s: [1]A = undefined;
                try runRegion(sc, m, li, .ffn_shared, &.{p[4]}, &s);
                const pc = try sc.concat(&.{ p[2], try sc.reshape(p[3], &.{ ci(dim(p[3], 0)), -1 }) }, 1);
                const yf = try sc.keep(try fx(src.ctx, @intCast(li), p[4], p[5], p[6], s[0], p[0], pc).get());
                pre.* = p[1];
                return abl.ablateExpanded(sc, m, p[0], yf, p[3]);
            };
            const ro = switch (src.math) {
                .source => |f| try sc.keep(try f(src.ctx, @intCast(li), p[4], p[5], p[6]).get()),
                .trunk => blk: {
                    const sl = try fetchSlots(sc, m, src, li, p[5]);
                    break :blk try slotRows(sc, m, &sl, p[4], p[6], li);
                },
            };
            var y: [1]A = undefined;
            // the shared expert committed now queues behind the hit wave.
            if (src.math == .source) {
                var s: [1]A = undefined;
                try runRegion(sc, m, li, .ffn_shared, &.{p[4]}, &s);
                const v = mlx.mlx_vector_array_new_data(&s, 1);
                defer _ = mlx.mlx_vector_array_free(v);
                try mlx.check(mlx.mlx_async_eval(v));
                try runRegion(sc, m, li, .ffn_post_shared, &.{ p[0], p[2], p[3], ro, s[0] }, &y);
            } else try runRegion(sc, m, li, .ffn_post, &.{ p[0], p[2], p[3], p[4], ro }, &y);
            pre.* = p[1];
            return abl.ablateExpanded(sc, m, p[0], y[0], p[3]);
        }
        if (m.tp != null) return tpFfn(sc, m, li, x, ao, &.{ .pre = a[0], .post = a[1], .comb = a[2] }, pre);
        return ffnStretch(sc, m, li, x, ao, &.{ .pre = a[0], .post = a[1], .comb = a[2] }, pre);
    }
    const mid = try blockAttn(sc, m, st, li, x, pre.*, p0, sh);
    // the replaying chunk's last decoder layer routes its last row only.
    const y = try abl.ablate(sc, m, if (sh.last_row and li < m.n_layers) try moeLast(sc, m, li, mid.h, sh.img) else try moe(sc, m, li, mid.h, sh.img));
    if (m.trace) |t| try t.put("ffn_{d}", .{li}, y);
    pre.* = mid.sf.pre;
    const out = try hcExpand(sc, mid.x1, y, &mid.sf);
    return out;
}

/// `block` for at most `dkern.max_rows` rows on the fused decode kernels (`decode/`), today's stretches where one is
/// missing; null (before any state moves) where a kernel declines the layer.
fn blockFused(sc: *Scope, m: *Dsv41Model, st: *State, li: usize, x: A, pre: *A, p0: usize, sh: *Shared) !?A {
    const kp = &(m.dec.in_proj orelse return null);
    const kq = m.dec.wq_b orelse return null;
    const ly = &m.layers[li];
    const ls = &st.layers[li];
    const L = dim(x, 0);
    const verify = st.verify != null;
    // The owner's plans (`decode/plan.zig`): these launches serve the call's rows; another answer declines the layer.
    if (!rowsServe(m, .in_proj, L, verify) or !rowsServe(m, .wq_b, L, verify)) return null;
    const a = try dkern.in_proj.run(sc, kp, m, ly, x, pre.*) orelse return null;
    const pos = try dkern.wq_b.rowsAt(sc, p0, L);
    // `MLX_SERVE_DSV41_FUSE_WQB_RING=1`: wq_b returns the window ring with these rows written (no slice_update launch).
    const kr = m.dec.wq_b_ring;
    const wr = if (kr != null and dkern.wq_b.ringOn()) try dkern.wq_b.runRing(sc, m, kq, ly, li, a.qa, a.kv, a.z, pos, .{ .kern = kr.?, .buf = ls.win.buf }) else null;
    const w = wr orelse try dkern.wq_b.run(sc, m, kq, ly, li, a.qa, a.kv, a.z, pos) orelse return null;
    if (w.ring.ctx != null) {
        engaged(m, 0, lev.line(.FUSE_WQB_RING));
        _ = mlx.mlx_array_free(ls.win.buf);
        ls.win.buf = sc.out(w.ring);
    } else try ls.win.write(w.kv_row, p0, sc.s);
    var comp_rows = none;
    var topk = none;
    if (ly.ratio > 0) {
        const clen = (p0 + L) / ly.ratio;
        if (ly.comp) |*cw| if (!rowsServe(m, .compressor, L, verify) or !try compressFused(sc, m, st, li, a.comp.?, p0)) {
            exactMissAt(m, li, .compressor, verify, L);
            try compressFrom(sc, m, st, li, cw, a.comp.?, p0);
        };
        if (ly.idx) |_| sh.topk = if (clen == 0) none else try indexerQ(sc, m, st, li, a.iw.?, w.q_idx.?, p0, sh);
        topk = sh.topk;
        if (clen > 0 and topk.ctx != null) comp_rows = try sc.keep(try st.layers[m.latest(li, Dsv41Model.isKvSource)].comp.?.view(clen, sc.s));
    }
    // Without NAX the owner runs an exact verify's tail a row at a time (attention, wo_a, wo_b and the MoE together).
    if (m.tp == null and L > 1 and kernelAt(m, .attention, L, verify) == .one_row) return try blockFusedRows(sc, m, st, li, x, pre, p0, &w, topk);
    return try blockTail(sc, m, st, li, x, pre, p0, w.q, w.sa, comp_rows, topk);
}

/// `blockFused` from attention on, over its rows' heads `q` and hc split `sa`: attention over the window and the picked
/// compressed rows, attn_out and the FFN. `pre` becomes the FFN's mix.
fn blockTail(sc: *Scope, m: *Dsv41Model, st: *State, li: usize, x: A, pre: *A, p0: usize, q: A, sa: Split, comp_rows: A, topk: A) !A {
    const ly = &m.layers[li];
    const ls = &st.layers[li];
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(m.cfg.head_dim)));
    const inv = ropeFor(m, li).inv;
    const L = dim(x, 0);
    const verify = st.verify != null;
    var oa: ?A = null;
    // The owner's kernels (`decode/plan.zig`): the fused attention and wo_a serve its answer for the call's rows (wo_a
    // `one_row`: WOA_PLAIN's GEMV, else wo_a's vector units, the plain step's at any row count).
    if (rowsServe(m, .attention, L, verify)) if (m.dec.attn) |ka| if (m.dec.wo_a) |kw| if (try attnPartials(sc, m, ka, q, ls.win, comp_rows, topk, p0, scale)) |p| {
        const meta = try attnMeta(sc, m, q, ls.win, comp_rows, topk, p0);
        const woa_k = kernelAt(m, .wo_a, L, verify);
        // `MLX_SERVE_DSV41_WOA_PLAIN=1`: the splits merged once, wo_a a plain grouped GEMV over the merged heads.
        if (m.dec.woa_plain) |kp| if (dkern.woa_plain.on()) if (try dkern.woa_plain.apply(sc, kp, m, ly, inv, meta, p.acc, p.m, p.l)) |v| {
            if (!m.dec.woa_plain_logged) log.info(lev.line(.WOA_PLAIN) ++ "\n", .{});
            m.dec.woa_plain_logged = true;
            oa = v;
        };
        if (oa == null) oa = try dkern.wo_a.apply(sc, m, ly, kw, m.dec.wo_a_counter, inv, meta, p.acc, p.m, p.l, woa_k);
    };
    if (oa == null) exactMissAt(m, li, .attention, verify, L);
    // `ffn_in` routes off wo_b's output, which a tensor split sums first and an ablation ablates before its expand.
    if (m.tp == null and m.ablation == null and rowsServe(m, .ffn_in, L, verify) and rowsServe(m, .wo_b, L, verify)) if (oa) |v| if (try ffnInFused(sc, m, ly, v, x, &sa)) |f| {
        if (f.sink) logOnce(&ffn_sink_logged, lev.line(.FFN_IN_SINK) ++ ": ffn_in launch 2's mix tail in its own launch, beside the MoE up\n");
        pre.* = f.sf.pre;
        if (rowsServe(m, .moe, L, verify)) {
            // `fuse.down_scale`: the fused fp4 launches put the down scale on the routes themselves.
            if (m.fuse.down_scale) if (try fusion.ffnDownScaled(sc, m, ly, f.h2, f.idx, f.wts, f.x1, &f.sf)) |y| return y;
            if (try ffnDecode(sc, m, ly, f.h2, f.idx, try routeScaled(sc, ly, f.idx, f.wts), f.x1, &f.sf)) |y| return y;
        }
        exactMissAt(m, li, .moe, verify, L);
        const wts = try routeScaled(sc, ly, f.idx, f.wts);
        return try hcExpand(sc, f.x1, try withShared(sc, m, ly, f.h2, try routed(sc, m, ly, f.h2, f.idx, wts)), &f.sf);
    };
    if (oa != null) exactMissAt(m, li, .ffn_in, verify, L);
    var ao: [1]A = undefined;
    if (oa) |v| ao[0] = try ly.wo_b.apply(sc, v) else try runRegion(sc, m, li, .attn_out, &.{try attnDecode(sc, m, ly, q, ls.win, comp_rows, topk, p0, scale, inv)}, &ao);
    if (m.tp != null) return try tpFfn(sc, m, li, x, try tpSum(sc, m, ao[0]), &sa, pre);
    return try ffnStretch(sc, m, li, x, try abl.ablate(sc, m, ao[0]), &sa, pre);
}

/// The fused decode attention's split partials: `MLX_SERVE_DSV41_ATTN_DEC` (on by default) on the shape-cut kernel where it serves, else
/// `dec_attn`.
fn attnPartials(sc: *Scope, m: *Dsv41Model, ka: mlx.mlx_fast_metal_kernel, q: A, win: Ring, comp_rows: A, topk: A, p0: usize, scale: f32) !?dkern.attn.Partials {
    if (m.dec.attn_tile) |kt| if (dkern.attn.tileOn()) if (try dkern.attn.partialsTile(sc, kt, m, q, win, comp_rows, topk, p0, scale)) |p| {
        if (!m.dec.attn_tile_logged) log.info(lev.line(.ATTN_DEC) ++ "\n", .{});
        m.dec.attn_tile_logged = true;
        return p;
    };
    return dkern.attn.partials(sc, ka, m, q, win, comp_rows, topk, p0, scale);
}

/// Row `l`'s compressed rows and picks as the plain step at `p0 + l` reads them (`blockFusedRows`): none, none where it
/// reads none.
fn rowPicks(sc: *Scope, m: *Dsv41Model, st: *State, li: usize, p0: usize, l: usize, topk: A, tr: usize) ![2]A {
    const ly = &m.layers[li];
    const p = p0 + l;
    if (ly.ratio == 0 or topk.ctx == null) return .{ none, none };
    const clen = (p + 1) / ly.ratio;
    const k = @min(@as(usize, m.cfg.dsv4_index_topk), (p + 1) / tr);
    if (clen == 0 or k == 0) return .{ none, none };
    return .{ try sc.keep(try st.layers[m.latest(li, Dsv41Model.isKvSource)].comp.?.view(clen, sc.s)), try sc.slice(try sc.slice(topk, 0, l, l + 1), -1, 0, k) };
}

/// The non-NAX tail's attention, each row at its own position over its own picks, then attn_out over all the rows on
/// the one-row kernel; null (nothing moved) where `rowQmv` declines wo_a or wo_b.
fn blockRowsAttnOut(sc: *Scope, m: *Dsv41Model, st: *State, li: usize, p0: usize, w: *const dkern.wq_b.Out, topk: A, tr: usize) !?A {
    const ly = &m.layers[li];
    const ls = &st.layers[li];
    if (ly.wo_a.s.ctx == null or ly.wo_b.s.ctx == null) return null;
    const L = dim(w.q, 0);
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(m.cfg.head_dim)));
    const inv = ropeFor(m, li).inv;
    var heads: [dkern.max_rows]A = undefined;
    for (0..L) |l| {
        const cr = try rowPicks(sc, m, st, li, p0, l, topk, tr);
        heads[l] = try attnDecode(sc, m, ly, try sc.slice(w.q, 0, l, l + 1), ls.win, cr[0], cr[1], p0 + l, scale, inv);
    }
    const r = try sc.concat(heads[0..L], 0); // [L, H, hd], inverse-roped
    const og = dim(ly.wo_a.w, 0);
    const ob = try sc.transpose(try sc.reshape(r, &.{ ci(L), ci(og), -1 }), &.{ 1, 0, 2 }); // [og, L, in]
    const oa = try rowQmv(sc, &ly.wo_a, ob) orelse return null; // [og, L, o_lora]
    const a = try sc.astype(try sc.reshape(try sc.transpose(oa, &.{ 1, 0, 2 }), &.{ ci(L), -1 }), m.act);
    return try rowQmv(sc, &ly.wo_b, a);
}

/// Layer `li`'s state the next plain step reads (`decode/exact_test.zig`): the window's last `sliding_window` rows, the
/// compressed rows and index keys so far, and the open pooling group's rows (none where the layer keeps none).
pub fn stateRowsForTest(sc: *Scope, m: *const Dsv41Model, st: *const State, li: usize) ![5]A {
    const ls = &st.layers[li];
    const n = st.n;
    const lo = n -| m.cfg.sliding_window;
    return .{
        if (n > lo) try ls.win.read(sc, lo, n) else none,
        if (ls.comp) |*r| (if (r.used > 0) try sc.keep(try r.view(r.used, sc.s)) else none) else none,
        if (ls.idx_k) |*r| (if (r.used > 0) try sc.keep(try r.view(r.used, sc.s)) else none) else none,
        ls.pend_kv,
        ls.pend_gate,
    };
}

/// The FFN stretch over an exact verify's rows: the hc expand, pre-norm and router over all the rows (one threadgroup a
/// row in each of their kernels, compiled as `.ffn_pre`), then each row's one-row MoE kernels (`ffnDecode` at L = 1, the
/// plain step's launch on that row's slices). The new stream and the FFN's mix, or null (nothing moved) where the
/// one-row MoE declines.
fn blockRowsFfn(sc: *Scope, m: *Dsv41Model, li: usize, x: A, ao: A, sa: *const Split) !?[2]A {
    const ly = &m.layers[li];
    const L = dim(x, 0);
    if (ly.experts.gu == null or ly.shared_gu == null or ly.experts.gate.qp.mode == .gguf) return null;
    var p: [7]A = undefined; // the new stream, the FFN's pre, post, comb, normed input, routes, weights
    try runRegion(sc, m, li, .ffn_pre, &.{ x, ao, sa.pre, sa.post, sa.comb }, &p);
    var ys: [dkern.max_rows]A = undefined;
    for (0..L) |l| {
        const sp: Split = .{ .pre = try sc.slice(p[1], 0, l, l + 1), .post = try sc.slice(p[2], 0, l, l + 1), .comb = try sc.slice(p[3], 0, l, l + 1) };
        ys[l] = try ffnDecode(sc, m, ly, try sc.slice(p[4], 0, l, l + 1), try sc.slice(p[5], 0, l, l + 1), try sc.slice(p[6], 0, l, l + 1), try sc.slice(p[0], 0, l, l + 1), &sp) orelse return null;
    }
    return .{ try sc.concat(ys[0..L], 0), p[1] };
}

/// The ratio the picks layer `li` reads were scored at: the latest indexer at or above it (0: none).
fn topkRatio(m: *const Dsv41Model, li: usize) usize {
    var j = li + 1;
    while (j > 0) : (j -= 1) if (m.layers[j - 1].idx != null) return m.ratio(j - 1);
    return 0;
}

/// An exact verify's rows past the batched projections (`in_proj`, `wq_b`, the window write, compression and the
/// indexer, whose per-row arithmetic does not depend on the row count), each through `blockTail` on its own as the
/// plain step at its position runs it (`Exact.tail`): its own compressed rows and its own picks, the first
/// min(index_topk, (p + 1) / ratio) of the block's (a row's picks come in index order, the groups it cannot see last as
/// -1), so attention's split count and chunking, the one-row attn_out projections and the one-row MoE kernels are the
/// serial step's.
fn blockFusedRows(sc: *Scope, m: *Dsv41Model, st: *State, li: usize, x: A, pre: *A, p0: usize, w: *const dkern.wq_b.Out, topk: A) !A {
    const ly = &m.layers[li];
    const L = dim(x, 0);
    if (L > dkern.max_rows) return error.Dsv41ExactWidth;
    const tr = topkRatio(m, li);
    if (topk.ctx != null and tr == 0) return error.Dsv41ExactPicks;
    var ys: [dkern.max_rows]A = undefined;
    var pres: [dkern.max_rows]A = undefined;
    // Without the NAX attention (whose partials feed the fused wo_a and ffn_in), the plain step's tail is attention,
    // the attn_out stretch (wo_a, wo_b) and the FFN stretch: each row's attention on its own, attn_out over all the
    // rows on the one-row kernel (`rowQmv`), each row's FFN on its own.
    // Under an ablation the row-wise shortcut skips the residual writes' ablations (`blockRowsFfn` ablates nothing,
    // and its fallback's `.ffn` region does neither), so it declines and each row runs `blockTail`, the plain step's
    // tail, which ablates `ao` and expands through `ffnStretch`.
    if (m.dec.attn == null and m.ablation == null) if (try blockRowsAttnOut(sc, m, st, li, p0, w, topk, tr)) |ao| {
        if (try blockRowsFfn(sc, m, li, x, ao, &w.sa)) |f| {
            pre.* = f[1];
            return f[0];
        }
        for (0..L) |l| {
            var out: [2]A = undefined;
            try runRegion(sc, m, li, .ffn, &.{ try sc.slice(x, 0, l, l + 1), try sc.slice(ao, 0, l, l + 1), try sc.slice(w.sa.pre, 0, l, l + 1), try sc.slice(w.sa.post, 0, l, l + 1), try sc.slice(w.sa.comb, 0, l, l + 1) }, &out);
            ys[l] = out[0];
            pres[l] = out[1];
        }
        pre.* = try sc.concat(pres[0..L], 0);
        return sc.concat(ys[0..L], 0);
    };
    for (0..L) |l| {
        const p = p0 + l;
        var comp_rows = none;
        var picks = none;
        if (ly.ratio > 0 and topk.ctx != null) {
            const clen = (p + 1) / ly.ratio;
            const k = @min(@as(usize, m.cfg.dsv4_index_topk), (p + 1) / tr);
            if (clen > 0 and k > 0) {
                picks = try sc.slice(try sc.slice(topk, 0, l, l + 1), -1, 0, k);
                comp_rows = try sc.keep(try st.layers[m.latest(li, Dsv41Model.isKvSource)].comp.?.view(clen, sc.s));
            }
        }
        var pr = try sc.slice(pre.*, 0, l, l + 1);
        const sa: Split = .{ .pre = try sc.slice(w.sa.pre, 0, l, l + 1), .post = try sc.slice(w.sa.post, 0, l, l + 1), .comb = try sc.slice(w.sa.comb, 0, l, l + 1) };
        ys[l] = try blockTail(sc, m, st, li, try sc.slice(x, 0, l, l + 1), &pr, p, try sc.slice(w.q, 0, l, l + 1), sa, comp_rows, picks);
        pres[l] = pr;
    }
    pre.* = try sc.concat(pres[0..L], 0);
    return sc.concat(ys[0..L], 0);
}

/// A tensor split's FFN at decode width, from the summed attention output `ao`: this rank's experts over the routes,
/// summed with the other ranks', then the hc expand. `pre` becomes the FFN's mix.
fn tpFfn(sc: *Scope, m: *Dsv41Model, li: usize, x: A, ao: A, sa: *const Split, pre: *A) !A {
    const ly = &m.layers[li];
    var p: [7]A = undefined; // the new stream, the FFN's pre, post, comb, normed input, routes, weights
    try runRegion(sc, m, li, .ffn_pre, &.{ x, ao, sa.pre, sa.post, sa.comb }, &p);
    pre.* = p[1];
    const part = try moeFused(sc, m, ly, p[4], p[5], p[6]) orelse try moePartial(sc, m, ly, p[4], p[5], p[6]);
    return hcExpand(sc, p[0], try tpSum(sc, m, part), &.{ .pre = p[1], .post = p[2], .comb = p[3] });
}

/// A block's FFN stretch at decode width from the attention's output `ao` and mix `sa`: the new stream, `pre` set to the
/// FFN's mix. Under an ablation it runs cut at the router (`ffn_pre`) so the FFN output is ablated before its hc
/// expand: a compiled stretch keeps the arrays it was traced with, so none holds an ablation.
fn ffnStretch(sc: *Scope, m: *const Dsv41Model, li: usize, x: A, ao: A, sa: *const Split, pre: *A) !A {
    if (m.ablation == null) {
        var o: [2]A = undefined; // the new stream, the FFN's mix
        try runRegion(sc, m, li, .ffn, &.{ x, ao, sa.pre, sa.post, sa.comb }, &o);
        pre.* = o[1];
        return o[0];
    }
    const ly = &m.layers[li];
    var p: [7]A = undefined; // the new stream, the FFN's pre, post, comb, normed input, routes, weights
    try runRegion(sc, m, li, .ffn_pre, &.{ x, ao, sa.pre, sa.post, sa.comb }, &p);
    pre.* = p[1];
    const ro = if (ly.experts.ext) |*e| try routedOutside(sc, m, e, p[4], p[5], p[6]) else try routed(sc, m, ly, p[4], p[5], p[6]);
    const y = try abl.ablate(sc, m, try withShared(sc, m, ly, p[4], ro));
    return hcExpand(sc, p[0], y, &.{ .pre = p[1], .post = p[2], .comb = p[3] });
}

/// The routed and shared rows this rank holds on the fused mxfp4 launches (`[R, dim]`), or null where they decline:
/// the down launch's hc expand over one copy with no residual and a unit post is the MoE output itself.
fn moeFused(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, h: A, idx: A, wts: A) !?A {
    const kf = fp4Decode(m) orelse return null;
    const act = try fp4Up(sc, m, kf, ly, h, idx, wts) orelse return null;
    const R = dim(h, 0);
    const one = &m.tp_units[R - 1];
    const y = try dkern.moe_fp4.moeDown(sc, kf, ly, act, idx, one.pre, one) orelse return null;
    return try sc.reshape(y, &.{ ci(R), ci(dim(h, 1)) });
}

/// wo_b through the routes on the fused `ffn_in` launches: the new stream, the FFN's normed input, split and routes, the
/// routes' weights without the down scale (`routeScaled`).
fn ffnInFused(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, oa: A, x: A, sa: *const Split) !?dkern.ffn_in.Out {
    const k = m.dec.ffn_in orelse return null;
    const wo = &ly.wo_b;
    if (wo.s.ctx == null or wo.qp.mode != .mxfp8 or wo.qp.bits != 8 or wo.qp.group_size != 32 or mlx.mlx_array_dtype(ly.gate_w) != .bfloat16) return null;
    const c = &m.cfg;
    const dims: dkern.ffn_in.Dims = .{ .rows = dim(x, 0), .d = c.hidden_size, .k = dim(oa, 1), .e = dim(ly.gate_w, 0), .top_k = ly.top_k, .iters = c.dsv4_hc_sinkhorn_iters, .norm = c.moe_route_norm and ly.top_k > 1 };
    const scal = try sc.keep(mlx.mlx_array_new_data(&[_]f32{c.router_scaling_factor}, &[_]c_int{1}, 1, .float32));
    return dkern.ffn_in.launch(sc, k, dims, dkern.ffn_in.weightsOf(ly), oa, x, sa, try hcEps(sc, m), scal);
}

/// A block up to its FFN: the stream after attention, the FFN's mix and the
/// normed FFN input.
pub const Mid = struct { x1: A, sf: Split, h: A };

pub fn blockAttn(sc: *Scope, m: *Dsv41Model, st: *State, li: usize, x: A, pre: A, p0: usize, sh: *Shared) !Mid {
    const ly = &m.layers[li];
    const pa = try hcPreNorm(sc, m, x, pre, &ly.hc_attn, ly.attn_norm);
    const sa = pa.sp;
    var h = pa.h;
    if (m.trace) |t| {
        try t.put("hc_pre_{d}", .{li}, sa.pre);
        try t.put("hc_post_{d}", .{li}, sa.post);
        try t.put("hc_comb_{d}", .{li}, sa.comb);
        try t.put("attn_in_{d}", .{li}, h);
    }
    h = try abl.ablate(sc, m, try attention(sc, m, st, li, h, p0, sh, null));
    if (m.trace) |t| try t.put("attn_{d}", .{li}, h);
    const pf = try hcExpandPreNorm(sc, m, x, h, &sa, sa.pre, &ly.hc_ffn, ly.ffn_norm);
    return .{ .x1 = pf.x1, .sf = pf.sp, .h = pf.h };
}

pub fn onehotPre(sc: *Scope, m: *const Dsv41Model, L: usize) !A {
    const hc = m.cfg.dsv4_hc_mult;
    const first = try sc.op2(mlx.mlx_equal, try sc.arange(0, hc), try sc.i(0));
    return sc.broadcast(try sc.astype(first, .float32), &.{ ci(L), ci(hc) });
}

/// The embedding rows of host `ids` in `dt`: the resident table's, or with the embedding pread the table's
/// rows read from the pack (`embed_tab`), the same bf16 bytes.
fn embedIds(m: *const Dsv41Model, sc: *Scope, ids: []const u32, dt: mlx.mlx_dtype) !A {
    const t = m.embed_tab orelse return m.embed.rows(sc, try sc.ints(@ptrCast(ids), &.{ci(ids.len)}), dt);
    const buf = try m.gpa.alloc(u8, ids.len * t.row_bytes);
    defer m.gpa.free(buf);
    try t.read(m.gpa, ids, buf);
    const x = try sc.keep(mlx.mlx_array_new_data(buf.ptr, &[_]c_int{ ci(ids.len), @intCast(t.hidden) }, 2, .bfloat16));
    return sc.astype(x, dt);
}
/// `t`'s one integer value; waits for the batch that computes `t` only (no new op on it).
fn hostToken(t: A) !u32 {
    try mlx.check(mlx.mlx_array_eval(t));
    return switch (mlx.mlx_array_dtype(t)) {
        .uint32 => (mlx.mlx_array_data_uint32(t) orelse return error.NoData)[0],
        .int32 => @intCast((mlx.mlx_array_data_int32(t) orelse return error.NoData)[0]),
        else => error.Dsv41GpuIdsUnsupported,
    };
}

fn asyncEval(x: A) !void {
    const vec = mlx.mlx_vector_array_new_data(&[_]A{x}, 1);
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_async_eval(vec));
}

pub fn evalAll(xs: []const A) !void {
    const vec = mlx.mlx_vector_array_new_data(xs.ptr, xs.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_eval(vec));
}

/// `evalAll` committed, not waited for.
fn asyncEvalAll(xs: []const A) !void {
    const vec = mlx.mlx_vector_array_new_data(xs.ptr, xs.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_async_eval(vec));
}
/// Advance `st` by `ids` and return the logits (f32, `[1, V]` for the last
/// position or `[L, V]` for every one; caller frees). Chunks wider than one
/// span run a layer at a time over all spans, evaluating per layer.
pub fn extend(m: *Dsv41Model, gpa: std.mem.Allocator, st: *State, ids: []const u32, want: Want) !A {
    return extendIds(m, gpa, st, .{ .host = ids }, want, null);
}

/// A chunk's tokens: on the host, or one decode token still on the GPU (a
/// sampler's output, any integer dtype).
pub const Ids = union(enum) { host: []const u32, gpu: A };

/// The Engram row ids of `ids` (host hash) for the chunk, appended to the history; caller frees.
fn engramIds(m: *const Dsv41Model, gpa: std.mem.Allocator, st: *State, ids: []const u32, images: bool) ![]u32 {
    const hs = &(m.hash orelse return &.{});
    const comp_ids = try gpa.alloc(u32, ids.len);
    defer gpa.free(comp_ids);
    for (ids, comp_ids) |t, *o| o.* = m.compressedId(t, images);
    const out = try gpa.alloc(u32, ids.len * hs.n_layers * hs.cols());
    errdefer gpa.free(out);
    hs.rows(st.hist.items, comp_ids, out);
    try st.hist.appendSlice(st.gpa, comp_ids);
    return out;
}

/// the Engram rows of `t1`, the round's bonus token and its verify's first
/// row at `st.n`, read now on GCD workers into the plugin's Engram LRU, a table each, for that verify (the round's draft
/// runs meanwhile); the history is not touched. A no-op on a pair's worker or without Engram layers.
pub fn engramEarly(m: *const Dsv41Model, st: *const State, t1: u32) void {
    if (m.pair != null or m.engrams.len == 0) return;
    const hs = &(m.hash orelse return);
    const nc = hs.cols();
    var out: [engram.MAX_LAYERS * engram.MAX_COLS]u32 = undefined;
    const comp = [_]u32{m.compressedId(t1, false)};
    hs.rows(st.hist.items, &comp, out[0 .. hs.n_layers * nc]);
    for (m.engrams, 0..) |*e, k| e.table.readEarly(k, out[k * nc ..][0..nc]);
}
/// The Engram rows of `ids` (the chunk at `st.n - ids.len`, whose hash is `rows`) as a prefetch: the one the
/// previous chunk started for it, or a new one; either way the prompt's next chunk is read behind. `m.ahead`
/// keeps a prefetch that still has a chunk to hand over; the caller finishes the other.
fn engramPrefetch(m: *Dsv41Model, gpa: std.mem.Allocator, st: *State, tables: []const *const engram.Table, ids: []const u32, rows: []const u32, span: usize, images: bool) !*engram.Prefetch {
    const hs = &m.hash.?;
    const p0 = st.n;
    const L = ids.len;
    const p1 = p0 + L;
    const mine = p1 <= m.prompt.len and std.mem.eql(u32, ids, m.prompt[p0..p1]);
    const adopted: ?*engram.Prefetch = if (m.ahead) |a| if (mine and a.covers(p0, L)) a else null else null;
    errdefer if (adopted) |a| a.finish();
    if (m.ahead != null and adopted == null) m.dropAhead();
    m.ahead = null;

    // The next chunk is expected as wide as this one; hist already holds this chunk.
    const w = if (mine) @min(m.prompt.len - p1, m.next_rows orelse L) else 0;
    const next = try gpa.alloc(u32, if (w > region_rows) w * hs.n_layers * hs.cols() else 0);
    defer gpa.free(next);
    if (next.len > 0) {
        const comp = try gpa.alloc(u32, w);
        defer gpa.free(comp);
        for (m.prompt[p1..][0..w], comp) |t, *o| o.* = m.compressedId(t, images);
        hs.rows(st.hist.items, comp, next);
    }
    const ahead_spec: engram.Prefetch.Spec = .{ .at = p1, .len = w, .ids = next };
    if (adopted) |a| {
        if (next.len > 0) m.ahead = try engram.Prefetch.start(gpa, tables, &.{ahead_spec}, hs.cols(), span);
        a.waited_ms = 0;
        return a;
    }
    const cur_spec: engram.Prefetch.Spec = .{ .at = p0, .len = L, .ids = rows };
    const pf = try engram.Prefetch.start(gpa, tables, if (next.len > 0) &.{ cur_spec, ahead_spec } else &.{cur_spec}, hs.cols(), span);
    if (next.len > 0) m.ahead = pf;
    return pf;
}

/// `extend` over `ids`. A GPU token goes out as its own batch and the layers
/// before the first Engram layer are queued on it before the host reads it
/// back for the hash: the GPU never waits on that round trip.
/// An image's rows for the chunk's `image_token_id` positions: `rows` is the request's `[1, N, dim]` (or
/// `[N, dim]`) soft tokens in prompt order, `offset` the rows earlier chunks consumed.
pub const VisionRows = struct { rows: A, offset: usize };

/// The rows of `vr` the image positions of `ids` take, in order (`[k, dim]`), or null when it has none.
pub fn chunkImageRows(sc: *Scope, m: *const Dsv41Model, ids: []const u32, vr: VisionRows) !?A {
    const k = m.imageRows(ids);
    if (k == 0) return null;
    const d = m.cfg.hidden_size;
    if ((vr.offset + k) * d > mlx.mlx_array_size(vr.rows)) return error.Dsv41VisionRowsShort;
    return try sc.astype(try sc.slice(try sc.reshape(vr.rows, &.{ -1, ci(d) }), 0, vr.offset, vr.offset + k), m.act);
}

/// `emb` with the image positions of `ids` taking `rows` (`chunkImageRows`) in order, the delimiters included; `mask`
/// marks them for the VL routing bias and the Engram pass-through.
pub fn spliceImages(sc: *Scope, m: *const Dsv41Model, emb: A, id_arr: A, ids: []const u32, rows: A, mask: *A) !A {
    const tok = m.cfg.image_token_id;
    const idx = try sc.a.alloc(i32, ids.len);
    defer sc.a.free(idx);
    var k: i32 = 0;
    for (ids, idx) |t, *o| {
        o.* = if (t == tok) k else 0;
        k += @intFromBool(t == tok);
    }
    try mlx.check(mlx.mlx_equal(mask, id_arr, try sc.i(@intCast(tok)), m.s));
    const picked = try sc.take(rows, try sc.ints(idx, &.{ci(ids.len)}), 0);
    return sc.where(try sc.expand(mask.*, -1), picked, emb);
}

/// Under `tp` a decode token still on the GPU steps every rank without a round trip when the other ranks can follow
/// (`tpPipeStep`); otherwise rank 0 reads it back and sends it with the step, as a host id goes.
fn extendIds(m: *Dsv41Model, gpa: std.mem.Allocator, st: *State, ids: Ids, want: Want, vision: ?VisionRows) !A {
    m.dropNext();
    if (want == .encode and (m.ced_split == null or m.pair != null or m.tp != null or st.verify != null)) return error.Dsv41EncodeUnsupported;
    // The pass runs under its state's ablation (`abl.ablate`), the caller's put back at its exit.
    const ablation_was = m.ablation;
    m.ablation = st.ablation;
    defer m.ablation = ablation_was;
    if (ids == .gpu) {
        if (mlx.mlx_array_size(ids.gpu) != 1 or m.pair != null or vision != null) return error.Dsv41GpuIdsUnsupported;
        if (m.tp != null and !try tpPipeStep(m, st, want)) {
            const one = [_]u32{try hostToken(ids.gpu)};
            return extendChunk(m, gpa, st, .{ .host = &one }, want, vision);
        }
    }
    return extendChunk(m, gpa, st, ids, want, vision);
}

/// Whether a tensor rank's decode step keeps its token on the GPU: a worker's always does (rank 0 handed it over as
/// one); rank 0's when the other ranks last stepped this live state to where it stands and the step needs nothing a
/// header carries (a snapshot, a verify, every row's logits).
fn tpPipeStep(m: *const Dsv41Model, st: *const State, want: Want) !bool {
    if (m.tp.?.rank != 0) return true;
    const pipe = clusterHooks().tp_pipe orelse return false;
    if (want != .last or st.verify != null or m.dec_state == null or st != &m.dec_state.?) return false;
    if (st.snap_at) |at| if (at == st.n + 1) return false;
    return pipe(m.state_gen, st.n);
}

/// Whether rank 0 of a tensor split hands decode steps over with their token on the GPU (`ClusterHooksState.tp_pipe`).
pub fn tpPipeOn() bool {
    return clusterHooks().tp_pipe != null;
}

/// Tensor parallel: rank 0's decode token `t` `[1]` int32 on every rank, gathered on the GPU; a worker's `t` only
/// takes its place in the gather (caller frees).
fn tpToken(m: *const Dsv41Model, gpa: std.mem.Allocator, t: A) !A {
    const gather = clusterHooks().tp_gather orelse return error.DsvTpNotJoined;
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    const mine = try sc.astype(try sc.reshape(t, &.{1}), .int32);
    return sc.out(try sc.slice(try sc.keep(try gather(mine)), 0, 0, 1));
}

/// Tensor-parallel rank past 0: one decode step on the state it stepped last, its token rank 0's (`tpToken`). Rank 0
/// hands one over only when nothing has moved that state since (`ClusterHooksState.tp_pipe`).
pub fn tpWorkerPipe(m: *Dsv41Model, gpa: std.mem.Allocator) !void {
    const st = if (m.dec_state) |*s| s else return error.DistPeerDiverged;
    if (st.verify != null) return error.DistPeerDiverged;
    const zero: i32 = 0;
    const t = mlx.mlx_array_new_data(&zero, &[_]c_int{1}, 1, .int32);
    defer _ = mlx.mlx_array_free(t);
    _ = mlx.mlx_array_free(try extendIds(m, gpa, st, .{ .gpu = t }, .last, null));
}

fn extendChunk(m: *Dsv41Model, gpa: std.mem.Allocator, st: *State, given: Ids, want: Want, vision: ?VisionRows) !A {
    const c = &m.cfg;
    const L = switch (given) {
        .host => |h| h.len,
        .gpu => |t| mlx.mlx_array_size(t),
    };
    if (st.decoder_stale and want != .encode and want != .replay and cedTail(m, st, L, want) == null) {
        return error.Dsv41DecodeOnStaleState;
    }
    const p0 = st.n;
    const hc = c.dsv4_hc_mult;
    const d = c.hidden_size;
    var rank0_tok: A = none;
    defer if (rank0_tok.ctx != null) {
        _ = mlx.mlx_array_free(rank0_tok);
    };
    if (given == .gpu) {
        if (L != 1 or m.pair != null) return error.Dsv41GpuIdsUnsupported;
        if (m.tp != null) rank0_tok = try tpToken(m, gpa, given.gpu);
    }
    const ids: Ids = if (rank0_tok.ctx != null) .{ .gpu = rank0_tok } else given;
    // a prompt chunk's Engram row ids hashed and their read thread started first, before the phase
    // change, the embedding and the spans' setup (a decode-sized chunk: after them, below). The thread copies the ids
    // and the tables it is handed, so nothing it reads depends on what follows.
    const images = vision != null;
    const span = m.span;
    const eng_on = m.pair == null and m.engrams.len > 0;
    const eng_tables = try gpa.alloc(*const engram.Table, if (eng_on) m.engrams.len else 0);
    defer gpa.free(eng_tables);
    for (eng_tables, m.engrams[0..eng_tables.len]) |*t, *e| t.* = &e.table;
    var eng_ids: []u32 = &.{};
    defer gpa.free(eng_ids);
    var prefetch: ?*engram.Prefetch = null;
    defer if (prefetch) |pf| if (m.ahead != pf) pf.finish();
    const eng_early = ids == .host and L > region_rows;
    if (eng_early) {
        // A prompt chunk: its codes go past the page cache while the cache has no room for them.
        const tight = eng_on and engram.cacheTight(system.getAvailableMemBytes(), system.getTotalMemBytes());
        for (m.engrams) |*e| e.table.pastCache(tight);
        eng_ids = try engramIds(m, gpa, st, ids.host, images);
        if (eng_on) prefetch = try engramPrefetch(m, gpa, st, eng_tables, ids.host, eng_ids, span, images);
    }
    // scratch_x1.zig: the prompt's regions let go before a decode forward.
    if (L <= region_rows) sx1.releaseAll();
    // the ring's regions let go before the phase change too, so its synchronize and clearCache take them
    // (not decode's capped cache).
    if (L <= region_rows) sat.releaseAll();
    if (m.streamed) |src| try src.phase(promptPhase(L, c.num_experts_per_tok, src.decode_ids));
    if (ids == .gpu) {
        const tv = mlx.mlx_vector_array_new_value(ids.gpu);
        defer _ = mlx.mlx_vector_array_free(tv);
        try mlx.check(mlx.mlx_async_eval(tv));
    }
    var img_rows: A = none;
    defer if (img_rows.ctx != null) {
        _ = mlx.mlx_array_free(img_rows);
    };
    if (vision) |vr| if (ids == .host) {
        var sc = Scope.init(gpa, m.s);
        defer sc.deinit();
        if (try chunkImageRows(&sc, m, ids.host, vr)) |r| img_rows = sc.out(r);
    };
    if (m.tp) |t| if (t.rank == 0 and ids == .host) {
        const step = clusterHooks().tp_step orelse return error.DsvTpNotJoined;
        // The other ranks know a state by its gen: only the module's own state steps alone.
        if (m.dec_state == null or st != &m.dec_state.?) return error.Dsv41TpStateNotLive;
        // An image's rows exist on this rank only: they ride with the step.
        if (img_rows.ctx != null) try evalAll(&.{img_rows});
        try step(ids.host, p0, if (st.snap_at) |at| at == p0 + L else false, want == .all, if (st.verify) |v| v.n0 == p0 else false, m.state_gen, if (img_rows.ctx != null) img_rows else null);
    };

    // Engram row ids for the whole chunk (host hash); the rows themselves are
    // read span by span at their layer (a prompt chunk's: hashed above).
    if (!eng_early and ids == .host) eng_ids = try engramIds(m, gpa, st, ids.host, images);
    const ncols: usize = if (m.hash) |*hs| hs.cols() else 0;

    // What crosses layers: each span's stream and mix, the picks attention
    // layers hand down, and the DSpark main rows; then the same for the
    // replay tail's spans when the chunk has one.
    const n_spans = (L + span - 1) / span;
    const tail = cedTail(m, st, L, want);
    // ced_lazy.zig: the last chunk's replay, still unevaluated, is dropped where this call replays its own tail (a
    // lead's rest does); any other call reads it.
    if (st.ced_lazy) {
        st.ced_lazy = false;
        if (tail != null or want == .encode) try cedDrop(m, st);
    }
    const n_tail = if (tail) |t| (t + span - 1) / span else 0;
    const targets: usize = if (m.n_mtp > 0) c.dsv4_n_dspark_target_layers else 0;
    // (+ 4: `Spans.whole`'s two slots for the chunk's spans and two for the tail's)
    const held = try gpa.alloc(A, (n_spans + n_tail) * (4 + targets) + 4);
    defer {
        for (held) |x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(x);
        };
        gpa.free(held);
    }
    @memset(held, none);
    var sp = spansOf(held, n_spans, targets, span, L, p0);
    sp.whole = held[held.len - 4 ..][0..2];
    if (want == .replay) sp.floor = p0;
    sp.eng_ids = eng_ids;
    sp.ncols = ncols;
    var img_mask: A = none;
    defer if (img_mask.ctx != null) {
        _ = mlx.mlx_array_free(img_mask);
    };
    {
        var sc = Scope.init(gpa, m.s);
        defer sc.deinit();
        const id_arr = switch (ids) {
            .host => |h| try sc.ints(@ptrCast(h), &.{ci(L)}),
            .gpu => |t| try sc.reshape(t, &.{1}),
        };
        // rows read from the pack take the ids on the host (a decode token still
        // on the GPU is read back).
        var gid: [1]u32 = undefined;
        var emb = if (m.embed_tab == null) try m.embed.rows(&sc, id_arr, m.act) else try embedIds(m, &sc, switch (ids) {
            .host => |h| h,
            .gpu => |t| blk: {
                gid[0] = try hostToken(t);
                break :blk &gid;
            },
        }, m.act);
        if (img_rows.ctx != null) {
            emb = try spliceImages(&sc, m, emb, id_arr, ids.host, img_rows, &img_mask);
            sp.img = img_mask;
        }
        // The embedding is the stream's first write.
        emb = try abl.ablate(&sc, m, emb);
        for (0..n_spans) |k| {
            const lo, const hi = sp.bounds(k);
            hold(&sp.xs[k], try sc.broadcast(try sc.expand(try sc.slice(emb, 0, lo, hi), 1), &.{ ci(hi - lo), ci(hc), ci(d) }));
            hold(&sp.pres[k], try onehotPre(&sc, m, hi - lo));
        }
    }

    // The chunk's Engram rows come off the SSD on a thread while the layers before them run (a
    // decode token's once it is read back), and the prompt's next chunk is read behind them: the
    // previous call already did the same for this one (a prompt chunk's: started above).
    if (!eng_early and eng_on and ids == .host) prefetch = try engramPrefetch(m, gpa, st, eng_tables, ids.host, eng_ids, span, images);
    sp.prefetch = prefetch;

    var from: usize = 0;
    // `MLX_SERVE_DSV41_ENGRAM_GPU_IDS`: the step's Engram ids hashed on the GPU; its token joins the history once the
    // step is committed (below), so no host wait sits inside it.
    var gpu_ids: A = none;
    defer if (gpu_ids.ctx != null) {
        _ = mlx.mlx_array_free(gpu_ids);
    };
    var kvc_plan: A = none;
    defer if (kvc_plan.ctx != null) {
        _ = mlx.mlx_array_free(kvc_plan);
    };
    // A step that fails after its look-up never writes the entries it took: the cache starts over.
    errdefer if (kvc_plan.ctx != null) if (m.kvc) |*kc| {
        kc.owner = std.math.maxInt(u64);
    };
    if (dkern.plan.kernelFor(planFacts(m, ids == .gpu and !images and (want == .last or want == .all)), .engram, L, false) == .engram_slots) if (m.engram_ids) |*ctx| {
        var sc = Scope.init(gpa, m.s);
        defer sc.deinit();
        gpu_ids = sc.out(try dkern.engram_ids.rows(&sc, &m.hash.?, ctx, st.hist.items, ids.gpu, 0));
        sp.eng_gpu = gpu_ids;
        engaged(m, 6, lev.line(.ENGRAM_GPU_IDS));
        // `MLX_SERVE_DSV41_ENGRAM_KV_CACHE`: a one-row step looks its partials up first.
        if (m.kvc) |*kc| if (L == 1 and want == .last) {
            if (st.kvc_owner == 0) st.kvc_owner = kc.newOwner();
            kvc_plan = sc.out(try kc.plan(&sc, st.kvc_owner, gpu_ids));
            sp.eng_plan = kvc_plan;
            engaged(m, 7, lev.line(.ENGRAM_KV_CACHE));
        };
    };
    if (ids == .gpu and m.engrams.len > 0 and gpu_ids.ctx == null) {
        var first = m.n_layers;
        for (m.engrams) |e| first = @min(first, e.layer);
        try runLayers(m, gpa, st, &sp, held, 0, first);
        var ev: std.ArrayList(A) = .empty;
        defer ev.deinit(gpa);
        for (held) |x| if (x.ctx != null) try ev.append(gpa, x);
        for (st.layers[0..first]) |*ls| try appendLayerState(gpa, &ev, ls);
        const vec = mlx.mlx_vector_array_new_data(ev.items.ptr, ev.items.len);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_async_eval(vec));
        const tok = try hostToken(ids.gpu);
        eng_ids = try engramIds(m, gpa, st, &.{tok}, images);
        sp.eng_ids = eng_ids;
        prefetch = try engramPrefetch(m, gpa, st, eng_tables, &.{tok}, eng_ids, span, images);
        sp.prefetch = prefetch;
        from = first;
    }
    if (m.pair) |p| {
        try runLayers(m, gpa, st, &sp, held, 0, p.lo);
        try exchange(m, gpa, &sp, p0, st.snap_at != null and st.snap_at.? == p0 + L, if (st.verify) |v| v.n0 == p0 else false);
        from = p.hi;
    }
    const enc_hi = if (tail != null or want == .encode) m.ced_split.? else m.n_layers;
    try runLayers(m, gpa, st, &sp, held, from, enc_hi);
    if (want == .encode) {
        try cedCompress(m, gpa, st, &sp, enc_hi);
        st.decoder_stale = true;
        st.n = p0 + L;
        m.ced_stats.encode_chunks += 1;
        m.ced_stats.encode_rows += L;
        log.info("[dsv41] CED prefill: {d} rows encoder-only\n", .{L});
        var ev: std.ArrayList(A) = .empty;
        defer ev.deinit(gpa);
        for (st.layers) |*ls| try appendLayerState(gpa, &ev, ls);
        try asyncEvalAll(ev.items);
        return none;
    }
    if (tail) |tl| {
        var tsp = spansOf(held[n_spans * (4 + targets) ..], n_tail, targets, span, tl, p0 + L - tl);
        tsp.whole = held[held.len - 2 ..][0..2];
        tsp.floor = tsp.p0;
        try cedReplayIn(m, gpa, st, &sp, &tsp, enc_hi);
        m.ced_stats.chunks += 1;
        m.ced_stats.skipped += L - tl;
        log.info("[dsv41] CED prefill: {d} rows encoder-only, replay {d} rows\n", .{ L - tl, tl });
        if (prefetch) |pf| log.debug("[dsv41] the chunk waited {d} ms on its Engram rows{s}\n", .{ pf.waited_ms, if (m.engrams[0].table.past_cache.load(.acquire)) ", codes past the page cache" else "" });
        try runLayers(m, gpa, st, &tsp, held, enc_hi, m.n_layers);
        sp = tsp;
    }
    st.n = p0 + L;
    if (want == .replay or tail != null) {
        st.decoder_stale = false;
    }

    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    if (m.n_mtp > 0) {
        var rows: std.ArrayList(A) = .empty;
        defer rows.deinit(gpa);
        for (0..sp.xs.len) |k| try rows.append(gpa, try sc.concat(sp.mh[k * targets ..][0..targets], -1));
        const all = try sc.concat(rows.items, 0); // [L, targets * dim]
        if (st.verify) |*v| {
            v.mh = sc.out(all);
        } else try commitMain(&sc, m, st, all, sp.p0);
    }
    if (want == .replay) {
        var ev: std.ArrayList(A) = .empty;
        defer ev.deinit(gpa);
        for (st.layers) |*ls| try appendLayerState(gpa, &ev, ls);
        for (st.ds) |r| try ev.append(gpa, r.buf);
        if (st.mh.ctx != null) try ev.append(gpa, st.mh);
        try evalAll(ev.items);
        return none;
    }

    // The final collapse uses the last layer's FFN mix.
    const exact_head = want == .all and L > 1 and kernelAt(m, .head, L, st.verify != null) == .one_row;
    var h: A = undefined;
    if (want == .last) {
        const k = sp.xs.len - 1;
        const rows = dim(sp.xs[k], 0);
        h = try hcCollapse(&sc, try sc.slice(sp.xs[k], 0, rows - 1, rows), try sc.slice(sp.pres[k], 0, rows - 1, rows));
    } else {
        var parts: std.ArrayList(A) = .empty;
        defer parts.deinit(gpa);
        // An exact verify collapses each row on its own, as a plain step collapses its one row.
        for (0..sp.xs.len) |k| if (exact_head) {
            for (0..dim(sp.xs[k], 0)) |r| try parts.append(gpa, try hcCollapse(&sc, try sc.slice(sp.xs[k], 0, r, r + 1), try sc.slice(sp.pres[k], 0, r, r + 1)));
        } else try parts.append(gpa, try hcCollapse(&sc, sp.xs[k], sp.pres[k]));
        h = try sc.concat(parts.items, 0);
    }
    // A tensor rank's logits are its rows of the head gathered with every rank's, a rank without a head its stream.
    const logits = try headLogits(&sc, m, h, want == .all and st.verify != null);
    // ced_lazy.zig: a replay that another replaying chunk of the prompt follows is left to its first reader: the
    // logits, the decoder layers' window rings and the DSpark rows stay unevaluated.
    const lazy = tail != null and ced_lazy.on() and m.tp == null and m.streamed == null and ids == .host and
        ced_lazy.defers(m.prompt, ids.host, p0, c.sliding_window, m.ced_min_skip, st.snap_at);
    if (lazy and !ced_lazy_logged.swap(true, .monotonic)) log.info(lev.line(.CED_LAZY) ++ ": a prompt chunk's CED replay left to its first reader (chunk at {d})\n", .{p0});
    var ev: std.ArrayList(A) = .empty;
    defer ev.deinit(gpa);
    if (!lazy) try ev.append(gpa, logits);
    for (st.layers, 0..) |*ls, li| if (lazy and li >= m.ced_split.?) try appendCaches(gpa, &ev, ls) else try appendLayerState(gpa, &ev, ls);
    if (!lazy) for (st.ds) |r| try ev.append(gpa, r.buf);
    st.ced_lazy = lazy;
    const vec = mlx.mlx_vector_array_new_data(ev.items.ptr, ev.items.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_async_eval(vec));
    // The step is on the GPU: its token (the previous step's output) joins the history now.
    if (gpu_ids.ctx != null) try st.hist.append(st.gpa, m.compressedId(try hostToken(ids.gpu), false));
    return sc.out(logits);
}

/// ced_lazy.zig: the last chunk's replay, never evaluated, dropped: the decoder layers' window rings and the DSpark
/// stages' start again as zeros (the next replay writes every row a read reaches) and its main row goes.
fn cedDrop(m: *const Dsv41Model, st: *State) !void {
    for (st.layers[m.ced_split.?..]) |*ls| try freshRing(&ls.win, m.s);
    for (st.ds) |*r| try freshRing(r, m.s);
    if (st.mh.ctx != null) _ = mlx.mlx_array_free(st.mh);
    st.mh = none;
    log.info("[dsv41] CED_LAZY: the replay before position {d} dropped: this chunk replays its own tail\n", .{st.n});
}

fn freshRing(r: *Ring, s: S) !void {
    const fresh = try Ring.init(r.cap, r.width, mlx.mlx_array_dtype(r.buf), s);
    r.deinit();
    r.* = fresh;
}

/// `appendLayerState` without the window ring: what the encoder side writes into a decoder layer.
fn appendCaches(gpa: std.mem.Allocator, ev: *std.ArrayList(A), ls: *const LState) !void {
    if (ls.comp) |r| if (r.buf.ctx != null) try ev.append(gpa, r.buf);
    if (ls.idx_k) |r| if (r.buf.ctx != null) try ev.append(gpa, r.buf);
    if (ls.pend_kv.ctx != null) try ev.append(gpa, ls.pend_kv);
    if (ls.pend_gate.ctx != null) try ev.append(gpa, ls.pend_gate);
}

fn monoUs() i64 {
    const io = std.Io.Threaded.global_single_threaded.io();
    return @intCast(@divTrunc(std.Io.Timestamp.now(io, .awake).toNanoseconds(), 1000));
}

/// Layers [lo, hi) over every span of `sp`, one layer at a time; `held` is every array crossing
/// layers, evaluated per layer when there are several spans.
pub fn runLayers(m: *Dsv41Model, gpa: std.mem.Allocator, st: *State, sp: *const Spans, held: []A, lo: usize, hi: usize) !void {
    const n_spans = sp.xs.len;
    // Wide spans run a layer's row-wise stages over the whole chunk, attention's core per span.
    const wide = n_spans > 1 and sp.span > region_rows and m.trace == null;
    // pass_async.zig: the pass's last wide layer is committed too.
    const last_async = wide and m.streamed == null and m.pair == null and m.tp == null and pass_async.on(sp.L);
    // The kept projection outputs: a kept set no wide layer of this pass took is let go at its end.
    defer tkeep.drop();
    defer hv2.drop();
    defer if (wide) keep_wide.passEnd();
    for (lo..hi) |li| {
        // Calibration (`abl.StreamTap`): the stream entering the layer, and after the last layer the stream leaving it.
        if (m.stream_tap) |t| try t.record(m.s, li, sp.xs);
        if (wide) try wideLayer(m, gpa, st, sp, li, li + 1 < hi, li > lo) else for (0..n_spans) |k| {
            // A span's intermediates are dropped as soon as it is built, so the
            // layer's evaluation frees each one when its consumers are done.
            var sc = Scope.init(gpa, m.s);
            defer sc.deinit();
            var x = try spanInAt(&sc, m, gpa, sp, li, k, st.verify != null);
            const a, const b = sp.bounds(k);
            var sh: Shared = .{ .topk = sp.topks[k], .cand = sp.cands[k], .floor = sp.floor, .img = try sp.imgSlice(&sc, a, b), .last_row = sp.floor != null and li + 1 == m.n_layers and k + 1 == n_spans and m.trace == null };
            var pre = sp.pres[k];
            x = try block(&sc, m, st, li, x, &pre, sp.p0 + k * sp.span, &sh);
            if (m.trace) |t| try t.put("stream_{d}", .{li}, x);
            hold(&sp.xs[k], x);
            hold(&sp.pres[k], pre);
            hold(&sp.topks[k], sh.topk);
            hold(&sp.cands[k], sh.cand);
        }
        if (li + 1 == m.n_layers) if (m.stream_tap) |t| try t.record(m.s, m.n_layers, sp.xs);
        const decode = n_spans == 1 and sp.L <= region_rows;
        if (n_spans > 1 or (decode and li + 1 < hi)) {
            var ev: std.ArrayList(A) = .empty;
            defer ev.deinit(gpa);
            for (held) |x| if (x.ctx != null) try ev.append(gpa, x);
            try appendLayerState(gpa, &ev, &st.layers[li]);
            // a wide layer with a wide one after it is committed, not waited for: the next layer's start
            // (its graph, its read-ahead's first buffers) runs under this one's tail.
            if (wide and (li + 1 < hi or last_async)) {
                const vec = mlx.mlx_vector_array_new_data(ev.items.ptr, ev.items.len);
                defer _ = mlx.mlx_vector_array_free(vec);
                try mlx.check(mlx.mlx_async_eval(vec));
                continue;
            }
            if (!decode) try evalAll(ev.items) else {
                // A decode step's graph takes the host about as long as the GPU
                // takes to run it: hand each layer over as it is built.
                const vec = mlx.mlx_vector_array_new_data(ev.items.ptr, ev.items.len);
                defer _ = mlx.mlx_vector_array_free(vec);
                try mlx.check(mlx.mlx_async_eval(vec));
            }
        }
    }
}

/// Host: every span's stream and mix to the worker, and back as they stand after its layers.
/// The picks and candidates restart at the next source layer (a valid cut is one).
fn exchange(m: *Dsv41Model, gpa: std.mem.Allocator, sp: *const Spans, p0: usize, snap: bool, verify: bool) !void {
    const xchg = clusterHooks().pair_exchange orelse return error.DsvPairNotJoined;
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    const back = try xchg(try sc.concat(sp.xs, 0), try sc.concat(sp.pres, 0), p0, snap, verify);
    _ = try sc.keep(back[0]);
    _ = try sc.keep(back[1]);
    for (0..sp.xs.len) |k| {
        const lo, const hi = sp.bounds(k);
        hold(&sp.xs[k], try sc.slice(back[0], 0, lo, hi));
        hold(&sp.pres[k], try sc.slice(back[1], 0, lo, hi));
        hold(&sp.topks[k], none);
        hold(&sp.cands[k], none);
    }
    // The whole stream: the spans are the worker's rows now.
    for (sp.whole) |*w| hold(w, none);
}

/// Worker: its layers over one step the host handed over (`x` [L, hc, dim], `pre` [L, hc]),
/// returning both as they stand after them (caller frees). The state follows the host's: a step
/// at 0 starts a new one, a step behind it rewinds to the snapshot, and `snap` takes one after.
/// A verify chunk arms the rollback anchors; the next step's position says how much of it the
/// host kept.
pub fn workerStep(m: *Dsv41Model, gpa: std.mem.Allocator, x: A, pre: A, p0: usize, snap: bool, verify: bool) ![2]A {
    const p = m.pair orelse return error.DsvNotPaired;
    try followVerify(m, p0);
    if (p0 == 0 or m.dec_state == null) {
        if (m.dec_state) |*old| old.deinit();
        m.dec_state = null;
        newGen(m);
        m.dec_state = try initState(m, gpa);
    } else if (p0 != m.dec_state.?.n and !try restoreAt(m, p0)) return error.DistPeerDiverged;
    const st = &m.dec_state.?;
    const L = dim(x, 0);
    const n_spans = (L + m.span - 1) / m.span;
    const held = try gpa.alloc(A, n_spans * 4);
    defer {
        for (held) |h| if (h.ctx != null) {
            _ = mlx.mlx_array_free(h);
        };
        gpa.free(held);
    }
    @memset(held, none);
    const sp = spansOf(held, n_spans, 0, m.span, L, p0);
    {
        var sc = Scope.init(gpa, m.s);
        defer sc.deinit();
        for (0..n_spans) |k| {
            const lo, const hi = sp.bounds(k);
            hold(&sp.xs[k], try sc.slice(x, 0, lo, hi));
            hold(&sp.pres[k], try sc.slice(pre, 0, lo, hi));
        }
    }
    if (verify) try armVerify(st, m.n_layers);
    try runLayers(m, gpa, st, &sp, held, p.lo, p.hi);
    st.n = p0 + L;
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    const xo = try sc.concat(sp.xs, 0);
    const po = try sc.concat(sp.pres, 0);
    var ev: std.ArrayList(A) = .empty;
    defer ev.deinit(gpa);
    try ev.appendSlice(gpa, &.{ xo, po });
    for (st.layers[p.lo..p.hi]) |*ls| try appendLayerState(gpa, &ev, ls);
    try evalAll(ev.items);
    if (snap) {
        st.snap_at = st.n;
        try snapshotIfDue(m);
    }
    return .{ sc.out(xo), sc.out(po) };
}

/// A worker's open verify chunk as its host left it: the next step's start is where the host kept it to.
fn followVerify(m: *Dsv41Model, p0: usize) !void {
    if (m.dec_state) |*st| try followVerifyOf(m, st, p0);
}

fn followVerifyOf(m: *Dsv41Model, st: *State, p0: usize) !void {
    const v = st.verify orelse return;
    if (p0 < v.n0 or p0 > st.n) return st.dropVerify();
    try finishVerify(m, st.gpa, st, p0 - v.n0);
}

/// Rank 0 tells the other ranks a state is gone (`ClusterHooksState.tp_free`).
pub fn tpFree(m: *const Dsv41Model, gen: u64) void {
    if (m.tp) |t| if (t.rank == 0) if (clusterHooks().tp_free) |free| free(gen);
}

/// What a snapshot read from disk sends the other ranks: its layers' caches and Engram history. The ranks build them
/// off the same summed stream through whole KV weights, so rank 0's are theirs; the DSpark windows too when every rank
/// drafts, else they are rank 0's alone.
pub fn tpLoadPlan(m: *const Dsv41Model, n: usize) !cache_codec.Plan {
    var l = try cacheLayout(m);
    if (!m.draft_shard) l.stages = 0;
    return cache_codec.Plan.init(l, n, 0);
}

/// `sn`'s tensors of `tpLoadPlan`, evaluated (caller frees with `freeArrays`).
pub fn tpLoadTensors(m: *const Dsv41Model, gpa: std.mem.Allocator, sn: *const Snap) ![]A {
    const p = try tpLoadPlan(m, sn.n);
    const out = try gpa.alloc(A, p.len);
    var made: usize = 0;
    errdefer freeArrays(gpa, out[0..made]);
    for (p.specs(), out) |spec, *o| {
        o.* = try snapshotTensor(m, sn, spec);
        made += 1;
    }
    try evalAll(out);
    return out;
}

pub fn freeArrays(gpa: std.mem.Allocator, xs: []const A) void {
    for (xs) |x| _ = mlx.mlx_array_free(x);
    gpa.free(xs);
}

/// Rank 0 read `sn` from disk: the other ranks get its tensors under its id.
pub fn tpLoad(m: *const Dsv41Model, gpa: std.mem.Allocator, sn: *const Snap) !void {
    const t = m.tp orelse return;
    if (t.rank != 0) return;
    const load = clusterHooks().tp_load orelse return error.DsvTpNotJoined;
    const xs = try tpLoadTensors(m, gpa, sn);
    defer freeArrays(gpa, xs);
    try load(sn.tp_id, sn.ids, xs);
}

/// Tensor-parallel rank past 0: rank 0's snapshot `id` read from disk, as `tpLoadPlan`'s tensors in order.
pub fn tpWorkerLoad(m: *const Dsv41Model, gpa: std.mem.Allocator, snaps: *Snaps, id: u64, ids: []const u32, tensors: []const A) !void {
    const p = try tpLoadPlan(m, ids.len);
    if (tensors.len != p.len) return error.DistPeerDiverged;
    const header = try gpa.alloc(u8, cache_codec.max_header);
    defer gpa.free(header);
    const names = try gpa.alloc([40]u8, p.len);
    defer gpa.free(names);
    const aux = try gpa.alloc(cache_abi.AuxTensor, p.len);
    defer gpa.free(aux);
    for (p.specs(), tensors, names, aux) |spec, x, *buf, *o| o.* = .{ .name = .of(try spec.name(buf)), .array = .{ .ctx = x.ctx } };
    const sn = try importSnapshot(m, gpa, ids, try p.encode(header), aux);
    defer gpa.destroy(sn);
    errdefer sn.deinit(gpa);
    if (snaps.fetchRemove(id)) |kv| {
        var old = kv.value;
        old.deinit(gpa);
    }
    try snaps.put(id, sn.*);
}

/// Rank 0 tells the other ranks what it did with a snapshot (`ClusterHooksState.tp_snap`).
pub fn tpSnap(m: *const Dsv41Model, op: SnapOp, a: u64, b: u64) void {
    if (m.tp) |t| if (t.rank == 0) if (clusterHooks().tp_snap) |f| f(op, a, b);
}

/// A tensor rank's halves of rank 0's prefix-cache snapshots, by the id rank 0 gave each.
pub const Snaps = std.AutoHashMap(u64, Snap);

pub fn dropSnaps(s: *Snaps, gpa: std.mem.Allocator) void {
    var it = s.valueIterator();
    while (it.next()) |sn| sn.deinit(gpa);
    s.deinit();
}

/// Tensor-parallel rank past 0: does with its copy of a snapshot what rank 0 did (`SnapOp`).
pub fn tpWorkerSnap(m: *Dsv41Model, gpa: std.mem.Allocator, parked: *Parked, snaps: *Snaps, op: SnapOp, a: u64, b: u64) !void {
    switch (op) {
        .capture => {
            const st = try tpStateOf(m, parked, a);
            // `b` is rank 0's position: a verify chunk no later step closed rolls back to it first (0: an older rank 0).
            if (b != 0) try followVerifyOf(m, st, @intCast(b));
            st.snap_at = st.n;
            try snapshotStateIfDue(st, a);
        },
        .take => {
            const st = try tpStateOf(m, parked, a);
            const sn = st.snap orelse return error.DistPeerDiverged;
            try snaps.put(b, sn);
            st.snap = null;
        },
        .restore => {
            const sn = snaps.getPtr(a) orelse return error.DistPeerDiverged;
            var fresh = try stateFromSnapshot(m, gpa, sn);
            errdefer fresh.deinit();
            try tpActivate(m, parked, b);
            if (m.dec_state) |*old| old.deinit();
            m.dec_state = fresh;
        },
        .clone => {
            const sn = snaps.getPtr(a) orelse return error.DistPeerDiverged;
            var copy = try sn.clone(gpa);
            errdefer copy.deinit(gpa);
            try snaps.put(b, copy);
        },
        .free => if (snaps.fetchRemove(a)) |kv| {
            var sn = kv.value;
            sn.deinit(gpa);
        },
    }
}

fn tpStateOf(m: *Dsv41Model, parked: *Parked, gen: u64) !*State {
    if (m.dec_state != null and m.state_gen == gen) return &m.dec_state.?;
    return parked.getPtr(gen) orelse error.DistPeerDiverged;
}

/// A tensor rank's states past the one the module holds, by the gen rank 0 gave each.
pub const Parked = std.AutoHashMap(u64, State);

pub fn dropParked(p: *Parked) void {
    var it = p.valueIterator();
    while (it.next()) |st| st.deinit();
    p.deinit();
}

/// Makes the state `gen` the module's, parking the one it held; a gen new here leaves none.
pub fn tpActivate(m: *Dsv41Model, parked: *Parked, gen: u64) !void {
    if (m.dec_state != null and m.state_gen == gen) return;
    if (m.dec_state) |st| {
        try parked.put(m.state_gen, st);
        m.dec_state = null;
    }
    if (parked.fetchRemove(gen)) |kv| m.dec_state = kv.value;
    m.state_gen = gen;
}

/// Tensor-parallel rank past 0: rank 0 dropped the state `gen`.
pub fn tpWorkerFree(m: *Dsv41Model, parked: *Parked, gen: u64) void {
    if (m.dec_state != null and m.state_gen == gen) {
        m.dec_state.?.deinit();
        m.dec_state = null;
    } else if (parked.fetchRemove(gen)) |kv| {
        var st = kv.value;
        st.deinit();
    }
}

/// Tensor-parallel rank past 0: one batched step rank 0 handed over (`ClusterHooksState.tp_batch`) over its states
/// `gens`, each first rolled back to where an open verify kept it.
pub fn tpWorkerBatch(m: *Dsv41Model, gpa: std.mem.Allocator, parked: *Parked, gens: []const u64, p0s: []const usize, chunks: []const []const u32, verify: bool) !void {
    var states: [region_rows]*State = undefined;
    for (gens, p0s, states[0..gens.len]) |g, p0, *o| {
        const st = if (m.dec_state != null and m.state_gen == g) &m.dec_state.? else parked.getPtr(g) orelse return error.DistPeerDiverged;
        try followVerifyOf(m, st, p0);
        if (st.n != p0) return error.DistPeerDiverged;
        o.* = st;
    }
    _ = mlx.mlx_array_free(try extendBatched(m, gpa, states[0..gens.len], gens, chunks, verify));
}

/// Tensor-parallel rank past 0: the step rank 0 handed over (`ClusterHooksState.tp_step`) on its state `gen`, on this
/// rank's slices. The state follows rank 0's as a pair worker's does (`workerStep`): a step at 0 starts a new one, a
/// step behind it rewinds to the snapshot, `snap` takes one after it, and a `verify` chunk rolls back to where the next
/// step starts.
pub fn tpWorkerStep(m: *Dsv41Model, gpa: std.mem.Allocator, parked: *Parked, gen: u64, ids: []const u32, p0: usize, snap: bool, want: Want, verify: bool, images: ?A) !void {
    try tpActivate(m, parked, gen);
    try followVerify(m, p0);
    if (p0 == 0 or m.dec_state == null) {
        if (m.dec_state) |*old| old.deinit();
        m.dec_state = null;
        m.dec_state = try initState(m, gpa);
    } else if (p0 != m.dec_state.?.n and !try restoreAt(m, p0)) return error.DistPeerDiverged;
    const st = &m.dec_state.?;
    if (verify) try armVerify(st, m.n_layers);
    const out = try extendIds(m, gpa, st, .{ .host = ids }, want, if (images) |r| .{ .rows = r, .offset = 0 } else null);
    _ = mlx.mlx_array_free(out);
    if (snap) {
        st.snap_at = st.n;
        try snapshotIfDue(m);
    }
}

/// Layer `li` over a wide chunk: the row-wise stages (hc mixes, projections, `attnOut`, the FFN half) run
/// once over all of the chunk's rows, attention's state-bound core per span, the MoE over `moe_rows` at a
/// time. A span-wide linear fills a few threadgroups per GPU core; the chunk's rows fill the GPU. New streams and mixes land in `sp.xs` / `sp.pres`.
/// `next_wide`: layer `li + 1` runs wide over the same spans next (next-layer staging predicts it here); `prev_wide`:
/// layer `li - 1` ran wide over them just before (and predicted this one).
fn wideLayer(m: *Dsv41Model, gpa: std.mem.Allocator, st: *State, sp: *const Spans, li: usize, next_wide: bool, prev_wide: bool) !void {
    // The kept projection outputs: the last wide layer's kept projection outputs to MLX's cache, for this layer's.
    tkeep.release();
    // scratch_attn.zig: the layer's attention spans on the ring (a streamed wide prompt layer on the GPU).
    _ = try sat.layerBegin(m.attn_gather != null and m.streamed != null and mlx.streamIsGpu(m.s), sp.span, m.cfg.num_attention_heads, m.cfg.sliding_window + m.cfg.dsv4_index_topk);
    defer sat.layerEnd();
    const n_spans = sp.xs.len;
    const ly = &m.layers[li];
    trunk_dump_li = if (env.get(.DSV41_TRUNK_DUMP) != null and std.mem.indexOfScalar(usize, &trunk_dump_layers, li) != null) li else null;
    defer trunk_dump_li = null;
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    const parts = try gpa.alloc(A, n_spans);
    defer gpa.free(parts);
    if (!try engramPass(&sc, m, gpa, sp, li, parts)) {
        for (parts, 0..) |*p, k| p.* = try spanIn(&sc, m, gpa, sp, li, k);
    }
    // The last wide layer's whole stream and mix when every span still holds its rows of them (this layer writes no
    // Engram rows, and nothing replaced a span since): the same words, no copy.
    const whole = sp.whole.len == 2 and sp.whole[0].ctx != null and (for (parts, sp.xs) |p, sx| {
        if (p.ctx != sx.ctx) break false;
    } else true);
    const x = if (whole) sp.whole[0] else try sc.concat(parts, 0);
    const pres = if (whole) sp.whole[1] else try sc.concat(sp.pres, 0);
    // The attention-side mix first, and the read-ahead's prediction from one more pass of its
    // norm kernel under the FFN's norm (the same collapse of the same rows with the same previous mix), not the op chain.
    // The attention's input is the same kernels' over the same arrays; only the predicted experts may round apart.
    // A layer the call before it read ahead for runs no read-ahead of its own (the attention's input then comes from the unfused kernels: the same kernels over the same
    // arrays).
    const ra_own = !prev_wide;
    const fused = m.streamed != null and m.streamed.?.read_ahead_fn != null and ra_own;
    var pa: Normed = undefined;
    var hp = none;
    if (fused) {
        // hc_fuse.zig: the mixes, the attention norm and the read-ahead's norm in one launch (`attnHcWide`).
        const r = try attnHcWide(&sc, m, x, pres, ly, ly.ffn_norm);
        pa = r.pa;
        hp = r.hp;
    }
    if (ra_own) if (m.streamed) |src| if (src.read_ahead_fn) |ra| try readAhead(&sc, m, ly, li, hp, sp.img, ra, src.ctx);
    // hc_v2.zig: the layer before's tail made this side for this stream, else one pass over it.
    const v2 = !fused and hv2.serves(m) and m.ablation == null;
    if (v2) pa = if (try hv2.take(&sc, li, x)) |r| r.n else (try hv2.attn(&sc, m, x, pres, &ly.hc_attn, ly.attn_norm)).n;
    if (!fused and !v2) pa = (try attnHcWide(&sc, m, x, pres, ly, null)).pa;
    const pos = try sc.i(ci(sp.p0));
    // The heads unroped and their roped tail apart, where the gather reads them (a trace keeps the whole roped heads it
    // records).
    const q_tail = m.attn_gather != null and m.trace == null and m.cfg.dsv4_rope_head_dim == 64 and m.cfg.head_dim % 64 == 0;
    const pj = try qkvProjWith(&sc, m, ly, ropeFor(m, li).fwd, pa.h, pos, q_tail);
    const heads = try gpa.alloc(A, n_spans);
    defer gpa.free(heads);
    var n_heads: usize = 0;
    const og: c_int = @intCast(m.cfg.dsv4_o_groups);
    // The chunk's spans share one dequantized `wo_a` (`DENSE_ROWS`).
    var woa_dense = none;
    // woa_rows.zig: an EXL3 `wo_a` over runs of `woa.spansPer` spans' grouped heads, one grouped linear a run
    // (`woaRun`); a run of one span is the span-by-span path.
    const run: usize = if (ly.wo_a.ext != null) @min(n_spans, woa.spansPer(sp.span)) else 1;
    // The span-by-span `wo_a` hands its rows' groups as views, joined once below (`attnOutAGroups`).
    const woa_join = run == 1 and m.tp == null and lev.onUnlessZero(.WOA_JOIN);
    if (woa_join and !woa_join_logged.swap(true, .monotonic)) log.info(lev.line(.WOA_JOIN) ++ " (layer {d}, spans {d})\n", .{ li, n_spans });
    const run_heads = try gpa.alloc(A, run);
    defer gpa.free(run_heads);
    var in_run: usize = 0;
    // The run's spans' grouped heads, dropped once the run's `wo_a` is built.
    var run_scope: ?Scope = null;
    defer if (run_scope) |*r| r.deinit();
    // an index layer's span picks evaluated a group at a time once the layer's indexer
    // scratch would pass the bound (a short prompt's layer: one group, its evaluation as before).
    const ig_r = m.ratio(li);
    const ig_g: usize = if (ly.idx != null and ig_r > 0) igroup.groupSpans(n_spans, sp.span, (sp.p0 + sp.L) / ig_r) else n_spans;
    var ig_start: usize = 0;
    // a KV-source layer's compressor for
    // every span first, in span order, each span's rows appended to the layer's caches (comp, idx_k) before any span's
    // attention takes a view of them. The appends then update one buffer in place, not a copy of the whole cache per
    // span kept alive by the spans' pending views, and each span's attention and indexer read their own causal prefix
    // (clen) of that one buffer: the same rows from the same compressor calls.
    const comp_first = ly.comp != null and sp.floor == null;
    // MLX_SERVE_DSV41_PF_COMP_BF16: the projection over every row first, each span's pooling on its rows of it.
    const comp_all: ?A = if (comp_first) try compProjBf16(&sc, m, li, &ly.comp.?, pa.h) else null;
    // MLX_SERVE_DSV41_PF_COMP_PASS: the spans' pooling in one pass of the same ops.
    const comp_pass = comp_first and comp_all != null and lev.onUnlessZero(.PF_COMP_PASS);
    if (comp_pass) try compressPass(&sc, m, st, li, &ly.comp.?, comp_all.?, sp);
    if (comp_first and !comp_pass) for (0..n_spans) |k| {
        const lo, const hi = sp.bounds(k);
        var csc = Scope.init(gpa, m.s);
        defer csc.deinit();
        if (comp_all) |cpj|
            try compressFrom(&csc, m, st, li, &ly.comp.?, try csc.slice(cpj, 0, lo, hi), sp.p0 + lo)
        else
            try compress(&csc, m, st, li, &ly.comp.?, try csc.slice(pa.h, 0, lo, hi), sp.p0 + lo);
    };
    // scratch_attn.zig: a full run's grouped heads straight into a run region (`[rows, og, in]`), its `wo_a` reading
    // the region: no join, no transpose (with an EXL3 `wo_a`).
    const heads_b = run > 1 and m.act == .bfloat16 and try sat.headsLayerBegin(ly.wo_a.ext != null, run * sp.span, m.cfg.dsv4_o_groups, @as(usize, m.cfg.num_attention_heads) / m.cfg.dsv4_o_groups * m.cfg.head_dim, m.act);
    defer sat.headsLayerEnd();
    const src_ratio = if (m.ratio(li) == 0) 0 else m.ratio(m.latest(li, Dsv41Model.isIndexSource));
    // MLX_SERVE_DSV41_PF_IDX_PASS: the indexer's queries and head weights over the pass, each span slicing its rows.
    var idx_q = none;
    var idx_w = none;
    if (ly.idx) |*iw| if (ig_r > 0 and sp.floor == null and m.trace == null and lev.onUnlessZero(.PF_IDX_PASS)) if (try idxHeadWeights(&sc, &iw.weights_proj, pa.h)) |w| {
        const c = &m.cfg;
        idx_w = w;
        idx_q = try ropeQat(&sc, m, try sc.reshape(try iw.wq_b.apply(&sc, pj.qr), &.{ ci(sp.L), ci(c.dsv4_index_n_heads), ci(c.dsv4_index_head_dim) }), m.rope_yarn.fwd, try sc.i(ci(sp.p0 + @intFromBool(idx_pass_plant))), 1.0, .fp4_ue8m0, .float32);
        _ = idx_pass_count.fetchAdd(1, .monotonic);
        if (!idx_pass_logged.swap(true, .monotonic)) log.info(lev.line(.PF_IDX_PASS) ++ " (layer {d}, {d} rows)\n", .{ li, sp.L });
    };
    for (0..n_spans) |k| {
        const lo, const hi = sp.bounds(k);
        // A span's core intermediates are dropped once built, as in the per-span path.
        var ssc = Scope.init(gpa, m.s);
        defer ssc.deinit();
        var sh: Shared = .{ .topk = sp.topks[k], .cand = sp.cands[k], .floor = sp.floor, .compressed = comp_first };
        if (idx_q.ctx != null) {
            sh.idx_q = try ssc.slice(idx_q, 0, lo, hi);
            sh.idx_w = if (idx_pass_mlx_w) try rowLinear(&ssc, &ly.idx.?.weights_proj, try ssc.slice(pa.h, 0, lo, hi)) else try ssc.slice(idx_w, 0, lo, hi);
        }
        var span_pj: Proj = .{ .q = try ssc.slice(pj.q, 0, lo, hi), .kv = try ssc.slice(pj.kv, 0, lo, hi), .qr = try ssc.slice(pj.qr, 0, lo, hi) };
        if (pj.qt.ctx != null) span_pj.qt = try ssc.slice(pj.qt, 0, lo, hi);
        // Whether this span's run takes a region (its `run` spans all of `sp.span` rows).
        if (heads_b) {
            const r0 = k - in_run;
            const full = r0 + run <= n_spans and sp.bounds(r0 + run - 1)[1] - sp.bounds(r0)[0] == run * sp.span;
            // Decided at the run's first span: a span that wrote the region hands back no heads to join.
            sat.headsSpan(in_run == 0 and full and runGathers(&m.cfg, src_ratio, sp.p0 + sp.bounds(r0)[0], sp.span, run), in_run == 0, in_run * sp.span);
        }
        var o_k = try attention(&ssc, m, st, li, try ssc.slice(pa.h, 0, lo, hi), sp.p0 + lo, &sh, span_pj);
        // Each span (or each run of spans) takes its own `wo_a`: the rows the chunk's `wo_b` reads, not the heads, are
        // joined. Heads the core handed back plain are roped and grouped here.
        if (!sh.grouped) o_k = try ssc.transpose(try ssc.reshape(try ropeTail(&ssc, m, o_k, ropeFor(m, li).inv, try ssc.i(ci(sp.p0 + lo)), 1.0), &.{ ci(hi - lo), og, -1 }), &.{ 1, 0, 2 });
        if (run > 1) {
            if (run_scope == null) run_scope = Scope.init(gpa, m.s);
            run_heads[in_run] = try run_scope.?.keep(ssc.out(o_k));
            in_run += 1;
            if (in_run == run or k + 1 == n_spans) {
                // A full run's `wo_a` over its published region; the region's next writers bind the run's `wo_a`
                // output.
                const r_region = if (heads_b) try sat.headsRunEnd(sc.s) else null;
                if (r_region) |rg| _ = try run_scope.?.keep(rg);
                heads[n_heads] = if (r_region != null)
                    try sc.keep(try attnOutARun(&run_scope.?, m, ly, r_region.?))
                else
                    try sc.keep(try woaRun(&run_scope.?, m, ly, run_heads[0..in_run]));
                if (r_region != null) try sat.headsReleased(heads[n_heads]);
                n_heads += 1;
                in_run = 0;
                run_scope.?.deinit();
                run_scope = null;
            }
        } else {
            if (woa_dense.ctx == null and ly.wo_a.s.ctx != null and ly.wo_a.denseAt(sp.L)) woa_dense = try ly.wo_a.dense(&sc, m.act);
            const wd: ?A = if (woa_dense.ctx != null) woa_dense else null;
            const oa = if (woa_join) try attnOutAGroups(&ssc, m, ly, o_k, wd) else try attnOutA(&ssc, m, ly, o_k, wd);
            // A tensor split sums each span's wo_b on the CPU stream while the GPU runs the next span's attention.
            heads[n_heads] = try sc.keep(ssc.out(if (m.tp != null) try tpSum(&ssc, m, try ly.wo_b.apply(&ssc, oa)) else oa));
            n_heads += 1;
        }
        hold(&sp.topks[k], sh.topk);
        hold(&sp.cands[k], sh.cand);
        if (igroup.endsGroup(k, ig_g, n_spans)) {
            var ig_ev: std.ArrayList(A) = .empty;
            defer ig_ev.deinit(gpa);
            for (ig_start..k + 1) |j| {
                if (sp.topks[j].ctx != null) try ig_ev.append(gpa, sp.topks[j]);
                if (sp.cands[j].ctx != null) try ig_ev.append(gpa, sp.cands[j]);
            }
            try evalAll(ig_ev.items);
            ig_start = k + 1;
        }
    }
    const joined = try sc.concat(heads[0..n_heads], 0);
    const wo_in = if (woa_join) try sc.reshape(joined, &.{ ci(sp.L), -1 }) else joined;
    if (m.tp == null) try trunkDump(&sc, "wo_b_in", wo_in);
    const y = try abl.ablate(&sc, m, if (m.tp != null) joined else (try pfint8.trunk(&sc, m, ly, .wo_b, wo_in, "wo_b")) orelse try ly.wo_b.apply(&sc, wo_in));
    // scratch_x1.zig: the streams after the attention into the prompt's x1 region (a streamed bank runs one MoE
    // group, so that group's output is the region's last reader's). Not under an ablation: the FFN's output is then
    // ablated against x1 after the call that would end the region's reads.
    const x1_scratch = m.streamed != null and sp.L >= scratch_rows and mlx.streamIsGpu(m.s) and m.ablation == null;
    const pf: Staged = if (v2) blk: {
        const r = try hv2.ffn(&sc, m, x, y, &pa.sp, &ly.hc_ffn, ly.ffn_norm);
        break :blk .{ .x1 = none, .sp = r.n.sp, .h = r.n.h, .z = r.z };
    } else if (x1_scratch) try hcExpandPreNormScratch(&sc, m, x, y, &pa.sp, pa.sp.pre, &ly.hc_ffn, ly.ffn_norm) else try hcExpandPreNorm(&sc, m, x, y, &pa.sp, pa.sp.pre, &ly.hc_ffn, ly.ffn_norm);
    // A streamed bank reads each layer's experts once per call: one MoE over all of its rows.
    const group = if (m.streamed != null) n_spans else @max(1, m.moe_rows / sp.span);
    var k0: usize = 0;
    while (k0 < n_spans) : (k0 += group) {
        const k1 = @min(n_spans, k0 + group);
        const lo = k0 * sp.span;
        const hi = sp.bounds(k1 - 1)[1];
        var gsc = Scope.init(gpa, m.s);
        defer gsc.deinit();
        const hg = try gsc.slice(pf.h, 0, lo, hi);
        const img = try sp.imgSlice(&gsc, lo, hi);
        const sf: Split = .{ .pre = try gsc.slice(pf.sp.pre, 0, lo, hi), .post = try gsc.slice(pf.sp.post, 0, lo, hi), .comb = try gsc.slice(pf.sp.comb, 0, lo, hi) };
        const x1g = if (v2) none else try gsc.slice(pf.x1, 0, lo, hi);
        // Next-layer staging: the next wide layer's routes predicted from this layer's FFN rows, staged during this
        // layer's call (a prediction only: the reads, never the routes). The early commits: the prediction's ids kept
        // for the call's early commits.
        var next_ids = none;
        if (next_wide and k0 == 0 and k1 == n_spans) if (m.streamed) |src| if (src.next_fn) |nf| {
            next_ids = try predictNext(&gsc, m, li, hg, img);
            try nf(src.ctx, @intCast(li + 1), next_ids).get();
        };
        // tail_fuse.zig: the routed call's combine and the hc expand in one kernel (the same words); one group over
        // every span with x1 in its region, and the next layer a wide one of this call whose launches before its hc
        // expand are the only readers of these streams (no read-ahead of its own, no DSpark row): the new streams over
        // the region. The call's last wide layer keeps the fresh buffer: its
        // streams are read after the call's last eval (the CED replay, the head, the next chunk).
        const into = pf.in_region and k0 == 0 and k1 == n_spans and next_wide and (m.n_mtp == 0 or m.dsparkTarget(li + 1) == null);
        // hc_v2.zig: x1 rebuilt from x and y, the new stream, and (one group, the next layer wide with this stream as
        // its own) the next layer's attention side.
        const v2t: ?hv2.Tail = if (v2) try v2Tail(&gsc, m, sp, li, x, y, &pa.sp, lo, hi, hg, img, &sf, next_wide and k0 == 0 and k1 == n_spans) else null;
        const xg = if (v2t) |t| t.x2 else if (try moeExpand(&gsc, m, li, hg, img, if (into) pf.x1 else x1g, &sf, .{ .next = next_ids, .ls = &st.layers[li] }, into)) |v| try abl.ablateExpanded(&gsc, m, x1g, v, sf.comb) else if (try mtail.tail(&gsc, m, li, hg, img, x1g, &sf)) |v| try abl.ablateExpanded(&gsc, m, x1g, v, sf.comb) else try hcExpand(&gsc, x1g, try abl.ablate(&gsc, m, try moe(&gsc, m, li, hg, img)), &sf);
        // scratch_x1.zig: the region's next writer waits for this, its last reader.
        if (x1_scratch and k1 == n_spans) try sx1.ps().x1.released(xg);
        for (k0..k1) |k| {
            const a, const b = sp.bounds(k);
            hold(&sp.xs[k], try gsc.slice(xg, 0, a - lo, b - lo));
            hold(&sp.pres[k], try gsc.slice(pf.sp.pre, 0, a, b));
        }
        // One group's output is the whole stream the spans now hold slices of.
        if (sp.whole.len == 2) {
            const one = k0 == 0 and k1 == n_spans;
            hold(&sp.whole[0], if (one) xg else none);
            hold(&sp.whole[1], if (one) pf.sp.pre else none);
            if (v2t) |t| if (t.next) |r| hv2.put(li + 1, sp.whole[0], r);
        }
        // The new streams (the call's tail kernel and its inputs' small ops) committed at the last group's end, before this group's and the layer's scopes are torn down: the GPU runs them during the
        // teardown and the layer's last eval (runLayers) finds them under way. The holds above have just freed the
        // previous streams, so the new ones take their place in the live set.
        if (k1 == n_spans) try asyncEvalAll(&.{xg});
    }
    // The kept projection outputs: the attention projections' large outputs (evaluated by the routed call) kept past
    // the teardown for the next wide layer of the pass: `wq_b`'s heads first, the attention norm's rows, the roped
    // tail.
    tkeep.layerEnd(&.{ pj.q, pa.h, pj.qt }, next_wide);
}
/// hc_v2.zig: rows `lo..hi`'s new stream from the layer's stream `x`, attention output `y`, attention split `sa`, the
/// MoE over the normed rows `h` (its rows, image rows `img`) and FFN split `sf` (its rows); with `fold`, the next layer's
/// attention side of it too, unless an Engram write changes that layer's stream first or the spans hold no whole
/// stream. A trunk bank's MoE hands over its parts and the tail kernel combines them (moe_tail.zig's words, which it
/// replaces); else the MoE's output rows.
fn v2Tail(sc: *Scope, m: *const Dsv41Model, sp: *const Spans, li: usize, x: A, y: A, sa: *const Split, lo: usize, hi: usize, h: A, img: A, sf: *const Split, fold: bool) !hv2.Tail {
    const rs: Split = .{ .pre = none, .post = try sc.slice(sa.post, 0, lo, hi), .comb = try sc.slice(sa.comb, 0, lo, hi) };
    const xr = try sc.slice(x, 0, lo, hi);
    const yr = try sc.slice(y, 0, lo, hi);
    const engram_next = for (m.engrams) |e| {
        if (e.layer == li + 1) break true;
    } else false;
    const next: ?hv2.Next = if (fold and sp.whole.len == 2 and li + 1 < m.n_layers and !engram_next) .{ .hc = &m.layers[li + 1].hc_attn, .norm_w = m.layers[li + 1].attn_norm } else null;
    const ly = &m.layers[li];
    const y2: hv2.Moe = if (ly.experts.ext == null and mlx.mlx_array_dtype(h) == m.act) blk: {
        const r = try route(sc, m, ly, h, img);
        break :blk .{ .parts = try moePrefillParts(sc, m, ly, h, r.idx, r.wts, try shared(sc, m, ly, h)) };
    } else .{ .rows = try moe(sc, m, li, h, img) };
    return hv2.tail(sc, m, xr, yr, &rs, y2, sf, next);
}
/// A full run's `wo_a` over its region `x` (`[rows, og, in]`, published): the plugin's grouped linear reads that
/// layout as it is (no join, no transpose), `[rows, og * o_lora]` in `m.act`, a new handle the caller frees.
fn attnOutARun(sc: *Scope, m: *Dsv41Model, ly: *const Layer, x: A) !A {
    const e = if (ly.wo_a.ext) |*e| e else return error.ScratchHeadsNoOutside;
    const L = dim(x, 0);
    return sc.out(try sc.astype(try sc.reshape(try sc.keep(try e.matmul(x, sc.s)), &.{ ci(L), -1 }), m.act));
}
/// One run's `wo_a` over its spans' grouped heads `parts` (`[og, rows_k, in]` each), their rows joined
/// (`[og, rows, in]`) through one `attnOutA`: `[rows, og * o_lora]` in `m.act`. A handle the caller frees.
fn woaRun(sc: *Scope, m: *Dsv41Model, ly: *const Layer, parts: []const A) !A {
    return sc.out(try attnOutA(sc, m, ly, try sc.concat(parts, 1), null));
}

/// A streamed prompt call's routes of layer `li` predicted before its attention (the FFN's input taken as the stream
/// collapsed with the previous mix), handed to the source to read while the attention runs. `hp`: that input, built by
/// `attnHcWide` beside the attention's norm.
fn readAhead(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, li: usize, hp: A, img: A, ra: anytype, ctx: *anyopaque) !void {
    const r = try route(sc, m, ly, hp, img);
    var host = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(host);
    try mlx.check(mlx.mlx_astype(&host, r.idx, .uint32, sc.s));
    try mlx.check(mlx.mlx_array_eval(host));
    const n = mlx.mlx_array_size(host);
    const ids = try sc.a.alloc(u16, n);
    defer sc.a.free(ids);
    for (ids, (mlx.mlx_array_data_uint32(host) orelse return error.NoData)[0..n]) |*o, v| o.* = @intCast(v);
    try ra(ctx, @intCast(li), ids).get();
}

/// Next-layer staging: wide layer `li + 1`'s routes predicted from layer `li`'s FFN rows `h` (its MoE's input, normed
/// with `li`'s FFN norm): `li + 1`'s gate over `h`, its columns scaled by the two norms' ratio (so `h` reads as normed
/// with `li + 1`'s), in `h`'s dtype, then its routing kernel; its ids uint32 [rows, k], unevaluated (the source starts
/// them behind `li`'s routing barrier). A prediction only: which records are read ahead, never which are routed.
fn predictNext(sc: *Scope, m: *const Dsv41Model, li: usize, h: A, img: A) !A {
    const nx = &m.layers[li + 1];
    const ratio = try sc.div(try sc.astype(nx.ffn_norm, .float32), try sc.astype(m.layers[li].ffn_norm, .float32));
    const w = try sc.astype(try sc.mul(try sc.astype(nx.gate_w, .float32), ratio), mlx.mlx_array_dtype(h));
    const logits = try sc.astype(try sc.matmul(h, try sc.transpose(w, &.{ 1, 0 })), .float32);
    return (try routeFrom(sc, m, nx, logits, img)).idx;
}
/// What crosses layers in `extend`: each span's stream and mix, the picks
/// attention layers hand down, the DSpark main rows, and the Engram row ids.
pub const Spans = struct {
    xs: []A,
    pres: []A,
    topks: []A,
    cands: []A,
    mh: []A,
    span: usize,
    L: usize,
    p0: usize,
    eng_ids: []const u32,
    ncols: usize,
    /// `MLX_SERVE_DSV41_ENGRAM_GPU_IDS`: a decode row's Engram row ids hashed on the GPU, in place of `eng_ids`.
    eng_gpu: A = none,
    /// `MLX_SERVE_DSV41_ENGRAM_KV_CACHE`: the step's cache plan for `eng_gpu` (`engram_kvc.Cache.plan`).
    eng_plan: A = none,
    prefetch: ?*engram.Prefetch = null,
    /// A replay tail's first position (`Shared.floor`).
    floor: ?usize = null,
    /// `[L]` bool, the chunk's rows inside an image span (none for text): they route by the VL bias and
    /// Engram leaves them untouched.
    img: A = none,
    /// two held slots, the last wide layer's whole stream `[L, hc, D]` and FFN mix,
    /// whose row slices `xs` / `pres` hold (none: not one array's slices); empty: no slots.
    whole: []A = &.{},
    /// A batch of states (`extendBatched`): span k is rows [offs[k], offs[k + 1]), each its own width.
    offs: []const usize = &.{},

    fn bounds(sp: *const Spans, k: usize) [2]usize {
        if (sp.offs.len > 0) return .{ sp.offs[k], sp.offs[k + 1] };
        const lo = k * sp.span;
        return .{ lo, @min(sp.L, lo + sp.span) };
    }

    fn imgSlice(sp: *const Spans, sc: *Scope, lo: usize, hi: usize) !A {
        return if (sp.img.ctx != null) try sc.slice(sp.img, 0, lo, hi) else none;
    }
};

/// `n` spans over rows [p0, p0 + L) in `held`'s slots: streams, mixes, picks, candidates, then `targets` DSpark
/// main rows per span.
fn spansOf(held: []A, n: usize, targets: usize, span: usize, L: usize, p0: usize) Spans {
    return .{ .xs = held[0..n], .pres = held[n .. 2 * n], .topks = held[2 * n .. 3 * n], .cands = held[3 * n .. 4 * n], .mh = held[4 * n .. 4 * n + n * targets], .span = span, .L = L, .p0 = p0, .eng_ids = &.{}, .ncols = 0 };
}

/// CED: layer `li`'s compressor over every row of `sp`: the decoder's global KV and index keys exist at every position.
fn cedCompress(m: *Dsv41Model, gpa: std.mem.Allocator, st: *State, sp: *const Spans, li: usize) !void {
    const ly = &m.layers[li];
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    if (cedHcWhole(m, sp)) {
        // `MLX_SERVE_DSV41_PF_CED_HC`: the hc pre-norm once over the pass's whole stream (a row's mixes and norm are
        // its own words whatever rows share the launch); the compressor still a span at a time (its linear's kernel
        // moves with M below `DENSE_ROWS`).
        if (!ced_hc_logged.swap(true, .monotonic)) log.info(lev.line(.PF_CED_HC) ++ " (layer {d}, rows {d}, spans {d})\n", .{ li, sp.L, sp.xs.len });
        _ = ced_hc_passes.fetchAdd(1, .monotonic);
        const pa = try hcPreNormWide(&sc, m, sp.whole[0], sp.whole[1], &ly.hc_attn, ly.attn_norm);
        const shift = ced_hc_plant.load(.monotonic);
        // `MLX_SERVE_DSV41_PF_CED_COMP`: each span's projection as today (its kernel moves with M), then one
        // `compressPass` over all of them: its rms, index keys a span's groups at a time and rope work per row.
        if (lev.onUnlessZero(.PF_CED_COMP) and shift == 0) {
            const cw = &ly.comp.?;
            const projs = try gpa.alloc(A, sp.xs.len);
            defer gpa.free(projs);
            for (0..sp.xs.len) |k| {
                const lo, const hi = sp.bounds(k);
                projs[k] = try compProj(&sc, m, li, cw, try sc.slice(pa.h, 0, lo, hi));
            }
            try compressPass(&sc, m, st, li, cw, try sc.concat(projs, 0), sp);
            if (!ced_comp_logged.swap(true, .monotonic)) log.info(lev.line(.PF_CED_COMP) ++ " (layer {d}, rows {d}, spans {d})\n", .{ li, sp.L, sp.xs.len });
            _ = ced_comp_passes.fetchAdd(1, .monotonic);
            return;
        }
        for (0..sp.xs.len) |k| {
            const lo, const hi = sp.bounds(k);
            const a = @min(lo + shift, sp.L - (hi - lo));
            try compress(&sc, m, st, li, &ly.comp.?, try sc.slice(pa.h, 0, a, a + hi - lo), sp.p0 + k * sp.span);
        }
        return;
    }
    for (sp.xs, sp.pres, 0..) |x, pre, k| {
        const pa = try hcPreNormWide(&sc, m, x, pre, &ly.hc_attn, ly.attn_norm);
        try compress(&sc, m, st, li, &ly.comp.?, pa.h, sp.p0 + k * sp.span);
    }
}

/// `cedCompress` takes the whole stream: the switch on, several spans whose one MoE group left the pass's stream and
/// mix whole (`Spans.whole`), on the GPU.
fn cedHcWhole(m: *const Dsv41Model, sp: *const Spans) bool {
    if (!lev.onUnlessZero(.PF_CED_HC) or sp.xs.len < 2 or sp.whole.len != 2 or !mlx.streamIsGpu(m.s)) return false;
    return sp.whole[0].ctx != null and sp.whole[1].ctx != null and dim(sp.whole[0], 0) == sp.L and dim(sp.whole[1], 0) == sp.L;
}
var ced_hc_logged: std.atomic.Value(bool) = .init(false);
var ced_comp_logged: std.atomic.Value(bool) = .init(false);
/// Passes whose CED compressor ran as one `compressPass` (`MLX_SERVE_DSV41_PF_CED_COMP`; a test's proof it engaged).
pub var ced_comp_passes: std.atomic.Value(u32) = .init(0);
/// Passes whose compressor took the whole stream (a test's proof the switch engaged).
pub var ced_hc_passes: std.atomic.Value(u32) = .init(0);
/// The planted control (tests only): each span's compressor reads the whole stream's rows this many rows late.
pub var ced_hc_plant: std.atomic.Value(usize) = .init(0);

/// CED: `cedCompress`, then `sp`'s last rows become `tsp`'s spans, the decoder's input; `sp`'s streams are released.
/// The rows before the tail get no decoder window KV, which no tail query reaches: the tail's band stops at its first
/// row.
fn cedReplayIn(m: *Dsv41Model, gpa: std.mem.Allocator, st: *State, sp: *const Spans, tsp: *const Spans, li: usize) !void {
    try cedCompress(m, gpa, st, sp, li);
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    // The tail's rows come from the spans it overlaps.
    const skip = sp.L - tsp.L;
    const k0 = skip / sp.span;
    const x = try sc.concat(sp.xs[k0..], 0);
    const pre = try sc.concat(sp.pres[k0..], 0);
    const off = skip - k0 * sp.span;
    for (0..tsp.xs.len) |k| {
        const lo, const hi = tsp.bounds(k);
        hold(&tsp.xs[k], try sc.slice(x, 0, off + lo, off + hi));
        hold(&tsp.pres[k], try sc.slice(pre, 0, off + lo, off + hi));
    }
    for ([_][]A{ sp.xs, sp.pres, sp.topks, sp.cands }) |slots| for (slots) |*s| hold(s, none);
}

/// Span `k`'s stream entering layer `li`: its Engram write, and its DSpark
/// main row when the layer is a target.
pub fn spanIn(sc: *Scope, m: *Dsv41Model, gpa: std.mem.Allocator, sp: *const Spans, li: usize, k: usize) !A {
    return spanInAt(sc, m, gpa, sp, li, k, false);
}

/// `spanIn` of an armed verify's span (`verify`), whose Engram write takes the kernel the owner gives it
/// (`decode/plan.zig`): under exact each row's plain step's.
pub fn spanInAt(sc: *Scope, m: *Dsv41Model, gpa: std.mem.Allocator, sp: *const Spans, li: usize, k: usize, verify: bool) !A {
    const lo, const hi = sp.bounds(k);
    var x = sp.xs[k];
    const kern = kernelAt(m, .engram, hi - lo, verify);
    for (m.engrams, 0..) |*e, ek| {
        if (e.layer != li) continue;
        const nc = sp.ncols;
        // `MLX_SERVE_DSV41_SPEC_ENGRAM_AHEAD`: a verify's kv made behind its draft, gated here.
        if (verify and kern == .rows and sp.img.ctx == null and sp.eng_gpu.ctx == null) if (m.eng_next) |*en| if (en.n == sp.p0 and lo == 0 and hi >= 2 and hi <= en.rows and en.kv[ek].ctx != null) {
            x = try engramGate(sc, m, e.qk, x, try sc.slice(en.kv[ek], 0, 0, hi));
            _ = eng_ahead_served.fetchAdd(1, .monotonic);
            if (!eng_ahead_logged.swap(true, .monotonic)) log.info(lev.line(.SPEC_ENGRAM_AHEAD) ++ ": a verify's Engram kv made behind its draft ({d} rows)\n", .{hi});
            if (m.trace) |tr| try tr.put("engram_{d}", .{li}, x);
            continue;
        };
        // `MLX_SERVE_DSV41_ENGRAM_GPU_IDS`: a decode step's write gathered from the wrapped table by the GPU's ids; an
        // exact verify's rows each the same slot write from their host-hashed ids.
        const fused: ?A = if (sp.eng_gpu.ctx != null)
            try dkern.engram_ids.write(sc, m, e, sp.eng_gpu, sp.eng_plan, ek, nc, x) orelse return error.Dsv41EngramGpuIdsDeclined
        else if (kern == .engram_slots and sp.img.ctx == null and sp.offs.len == 0)
            try dkern.engram_ids.writeRows(sc, m, e, sp.eng_ids, m.engrams.len, lo, hi, ek, nc, x)
        else
            null;
        if (fused == null and kern == .engram_slots) exactMiss(m, li, .engram);
        const rows = if (fused != null) none else if (sp.prefetch) |pf| blk: {
            // A batch reads grid k, state k's rows, as one span.
            const raw = if (sp.offs.len > 0) try pf.take(k, ek, 0) else try pf.take(sp.p0, ek, k);
            defer raw.deinit(gpa);
            break :blk try sc.keep(try e.table.dequantTo(raw, (hi - lo) * nc, .float32, sc.s));
        } else try engramGathered(sc, m, gpa, sp, e, ek, lo, hi);
        const y = fused orelse try engramWrite(sc, m, e, x, try sc.reshape(rows, &.{ ci(hi - lo), -1 }), kern);
        // An image span's rows get no Engram write (the reference shuts their gate).
        x = if (sp.img.ctx != null) try sc.where(try sc.expand(try sc.expand(try sp.imgSlice(sc, lo, hi), -1), -1), x, y) else y;
        if (m.trace) |t| try t.put("engram_{d}", .{li}, x);
    }
    if (m.n_mtp > 0) if (m.dsparkTarget(li)) |t| {
        hold(&sp.mh[k * m.cfg.dsv4_n_dspark_target_layers + t], try sc.astype(try sc.mean(try sc.astype(x, .float32), 1, false), m.act));
    };
    return x;
}

/// Span rows [lo, hi)'s Engram rows of table `ek` gathered from the table (no prefetch).
fn engramGathered(sc: *Scope, m: *const Dsv41Model, gpa: std.mem.Allocator, sp: *const Spans, e: *const EngramLayer, ek: usize, lo: usize, hi: usize) !A {
    const nc = sp.ncols;
    const mine = try gpa.alloc(u32, (hi - lo) * nc);
    defer gpa.free(mine);
    for (lo..hi) |t| @memcpy(mine[(t - lo) * nc ..][0..nc], sp.eng_ids[(t * m.engrams.len + ek) * nc ..][0..nc]);
    return sc.keep(try e.table.gather(gpa, mine, sc.s));
}

/// `MLX_SERVE_DSV41_PF_ENGRAM_PASS`: every span's stream entering Engram layer `li` (`spanIn`'s words but for the
/// sums' order) into `parts`, the layer's `wkv` run once over each run of `woa.spansPer` spans' rows (M = the run's
/// rows, not a span's 256) and the gate span by span on its slice; false (nothing taken) where it declines: the
/// switch off, a batch, a trace, a DSpark target, a CPU stream, not one Engram table a layer.
fn engramPass(sc: *Scope, m: *Dsv41Model, gpa: std.mem.Allocator, sp: *const Spans, li: usize, parts: []A) !bool {
    if (!lev.onUnlessZero(.PF_ENGRAM_PASS) or !mlx.streamIsGpu(sc.s) or m.trace != null) return false;
    if (sp.eng_gpu.ctx != null or sp.offs.len > 0 or (m.n_mtp > 0 and m.dsparkTarget(li) != null)) return false;
    var found: ?usize = null;
    for (m.engrams, 0..) |*e, ek| if (e.layer == li) {
        if (found != null) return false;
        found = ek;
    };
    const ek = found orelse return false;
    const e = &m.engrams[ek];
    if (!engram_pass_logged.swap(true, .monotonic)) log.info(lev.line(.PF_ENGRAM_PASS) ++ " (layer {d}, spans {d})\n", .{ li, sp.xs.len });
    const per = woa.spansPer(sp.span);
    var k0: usize = 0;
    while (k0 < sp.xs.len) : (k0 += per) {
        const k1 = @min(sp.xs.len, k0 + per);
        const rows = try gpa.alloc(A, k1 - k0);
        defer gpa.free(rows);
        for (k0..k1, rows) |k, *r| {
            const lo, const hi = sp.bounds(k);
            const raw_rows = if (sp.prefetch) |pf| blk: {
                const raw = try pf.take(sp.p0, ek, k);
                defer raw.deinit(gpa);
                break :blk try sc.keep(try e.table.dequantTo(raw, (hi - lo) * sp.ncols, .float32, sc.s));
            } else try engramGathered(sc, m, gpa, sp, e, ek, lo, hi);
            r.* = try sc.astype(try sc.reshape(raw_rows, &.{ ci(hi - lo), -1 }), m.act);
        }
        try engramRun(sc, m, e, sp.xs[k0..k1], rows, parts[k0..k1]);
        // An image span's rows get no Engram write (the reference shuts their gate).
        if (sp.img.ctx != null) for (k0..k1) |k| {
            const lo, const hi = sp.bounds(k);
            parts[k] = try sc.where(try sc.expand(try sc.expand(try sp.imgSlice(sc, lo, hi), -1), -1), sp.xs[k], parts[k]);
        };
    }
    return true;
}

/// One run's Engram writes: the spans' rows `rows` (activation dtype) through one `wkv`, each span's stream `xs[k]`
/// gated on its slice of it into `out[k]`.
fn engramRun(sc: *Scope, m: *const Dsv41Model, e: *const EngramLayer, xs: []const A, rows: []const A, out: []A) !void {
    const kv = try engramWkv(sc, e, if (rows.len == 1) rows[0] else try sc.concat(rows, 0));
    var at: usize = 0;
    for (xs, rows, out) |x, r, *o| {
        const n = dim(r, 0);
        o.* = try engramGate(sc, m, e.qk, x, try sc.slice(kv, 0, at, at + n));
        at += n;
    }
}
var engram_pass_logged: std.atomic.Value(bool) = .init(false);

// ── compiled decode stretches ────────────────────────────────────────────

/// Blocks of at most this many rows (decode, DSpark and copy verify) take the decode-width kernels, whose grids carry the
/// rows, and run the stretches around attention's state as compiled graphs, one per layer: what precedes attention, its
/// projections, and the FFN half of the block.
pub const region_rows = 16;

/// With a streamed bank the FFN stretch runs as three (`ffn_pre`, `ffn_act`, `ffn_post`) around the source's host
/// barrier, cut where `ffn` has no fusable op across the cut.
pub const Region = enum { attn_in, q_kv, q_rows, attn_out, ffn, ffn_pre, ffn_act, ffn_post, ffn_shared, ffn_post_shared };
const LayerRegions = struct {
    m: *Dsv41Model,
    li: usize,
    fns: [std.enums.values(Region).len]mlx.mlx_closure = @splat(.{}),
};

/// Whether a call of `rows` rows runs a streamed bank's prompt phase: past the decode regions, or more routed ids than a
/// decode-phase call holds (`Routed.decode_ids`).
pub fn promptPhase(rows: usize, top_k: usize, decode_ids: usize) bool {
    return rows > region_rows or rows * top_k > decode_ids;
}

/// Whether one fetch serves `rows` rows' routes: a bank that returns slots (`.trunk`) takes `Routed.decode_ids` experts a call.
fn fetchServes(m: *const Dsv41Model, rows: usize) bool {
    const src = m.streamed orelse return true;
    return src.math == .source or rows * m.cfg.num_experts_per_tok <= src.decode_ids;
}

pub fn compiledAt(m: *const Dsv41Model, rows: usize) bool {
    return rows <= region_rows and m.regions.len > 0 and m.trace == null;
}

fn compileRegions(m: *Dsv41Model) !void {
    m.regions = try m.gpa.alloc(LayerRegions, m.n_layers);
    for (m.regions, 0..) |*r, li| r.* = .{ .m = m, .li = li };
    for (m.regions) |*r| inline for (comptime std.enums.values(Region)) |kind| {
        const raw = mlx.mlx_closure_new_func_payload(&RegionBody(kind).call, @ptrCast(r), null);
        defer _ = mlx.mlx_closure_free(raw);
        try mlx.check(mlx.mlx_compile(&r.fns[@backingInt(kind)], raw, false));
    };
}

fn freeRegions(m: *Dsv41Model) void {
    for (m.regions) |r| for (r.fns) |f| if (f.ctx != null) {
        _ = mlx.mlx_closure_free(f);
    };
    m.gpa.free(m.regions);
    m.regions = &.{};
}

pub fn runRegion(sc: *Scope, m: *const Dsv41Model, li: usize, comptime kind: Region, args: []const A, out: []A) !void {
    const in = mlx.mlx_vector_array_new_data(args.ptr, args.len);
    defer _ = mlx.mlx_vector_array_free(in);
    var res = mlx.mlx_vector_array_new();
    defer if (res.ctx != null) {
        _ = mlx.mlx_vector_array_free(res);
    };
    const r = &m.regions[li];
    const f = r.fns[@backingInt(kind)];
    // A stretch left uncompiled (`compileRegions`): its body, eager, sets `res` to its outputs.
    if (f.ctx == null) {
        _ = mlx.mlx_vector_array_free(res);
        res = .{ .ctx = null };
        try RegionBody(kind).run(r.m, li, &res, in);
    } else {
        try mlx.check(mlx.mlx_closure_apply(&res, f, in));
    }
    for (out, 0..) |*o, i| {
        var x = mlx.mlx_array_new();
        o.* = try sc.res(mlx.mlx_vector_array_get(&x, res, i), &x);
    }
}

fn RegionBody(comptime kind: Region) type {
    return struct {
        fn call(res: *mlx.mlx_vector_array, in: mlx.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
            const r: *const LayerRegions = @ptrCast(@alignCast(payload.?));
            run(r.m, r.li, res, in) catch return -1;
            return 0;
        }

        fn run(m: *Dsv41Model, li: usize, res: *mlx.mlx_vector_array, in: mlx.mlx_vector_array) !void {
            const ly = &m.layers[li];
            var a: [8]A = undefined;
            const n = mlx.mlx_vector_array_size(in);
            for (a[0..n], 0..) |*x, i| {
                x.* = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_vector_array_get(x, in, i));
            }
            defer for (a[0..n]) |x| {
                _ = mlx.mlx_array_free(x);
            };
            var sc = Scope.init(std.heap.page_allocator, m.s);
            defer sc.deinit();
            switch (kind) {
                // x, the previous FFN mix -> the attention's mix and its normed input
                .attn_in => {
                    const pa = try hcPreNorm(&sc, m, a[0], a[1], &ly.hc_attn, ly.attn_norm);
                    res.* = mlx.mlx_vector_array_new_data(&.{ pa.sp.pre, pa.sp.post, pa.sp.comb, pa.h }, 4);
                },
                // the attention's input and position -> its query, window row and query latent
                .q_kv => {
                    const pj = try qkvProj(&sc, m, ly, ropeFor(m, li).fwd, a[0], a[1]);
                    res.* = mlx.mlx_vector_array_new_data(&.{ pj.q, pj.kv, pj.qr }, 3);
                },
                // a batch's attention inputs -> their query heads, window rows and query latents, before the rope
                .q_rows => {
                    const pj = try qkvRows(&sc, m, ly, a[0]);
                    res.* = mlx.mlx_vector_array_new_data(&.{ pj.q, pj.kv, pj.qr }, 3);
                },
                // the inverse-roped attention heads -> the attention's output
                .attn_out => res.* = mlx.mlx_vector_array_new_data(&.{try attnOutRoped(&sc, m, ly, a[0])}, 1),
                // x, the attention's output and mix -> the new stream and the FFN's pre
                .ffn => {
                    const sa: Split = .{ .pre = a[2], .post = a[3], .comb = a[4] };
                    const pf = try hcExpandPreNorm(&sc, m, a[0], a[1], &sa, a[2], &ly.hc_ffn, ly.ffn_norm);
                    const x1 = pf.x1;
                    const r = try route(&sc, m, ly, pf.h, none);
                    const y = try ffnDecode(&sc, m, ly, pf.h, r.idx, r.wts, x1, &pf.sp) orelse try hcExpand(&sc, x1, try withShared(&sc, m, ly, pf.h, try routed(&sc, m, ly, pf.h, r.idx, r.wts)), &pf.sp);
                    res.* = mlx.mlx_vector_array_new_data(&.{ y, pf.sp.pre }, 2);
                },
                // `ffn` up to the router: the new stream, the FFN's mix, its normed input and its routes
                .ffn_pre => {
                    const sa: Split = .{ .pre = a[2], .post = a[3], .comb = a[4] };
                    const pf = try hcExpandPreNorm(&sc, m, a[0], a[1], &sa, a[2], &ly.hc_ffn, ly.ffn_norm);
                    const r = try route(&sc, m, ly, pf.h, none);
                    res.* = mlx.mlx_vector_array_new_data(&.{ pf.x1, pf.sp.pre, pf.sp.post, pf.sp.comb, pf.h, r.idx, r.wts }, 7);
                },
                // `routed`'s gate and up rows and the weights -> the weighted activation
                .ffn_act => {
                    const L = dim(a[0], 0);
                    const k = dim(a[0], 1);
                    res.* = mlx.mlx_vector_array_new_data(&.{try sc.astype(try sc.mul(try clampedSwiglu(&sc, a[0], a[1], m.cfg.dsv4_swiglu_limit), try sc.reshape(a[2], &.{ ci(L), ci(k), 1, 1 })), m.act)}, 1);
                },
                // the new stream, the FFN's post and comb, its normed input and the weighted rows (or a source's routed
                // sum) -> the new stream
                .ffn_post => {
                    const sp: Split = .{ .pre = none, .post = a[1], .comb = a[2] };
                    const ro = if (mlx.getShape(a[4]).len == 2) a[4] else try rowSum(&sc, a[4]);
                    res.* = mlx.mlx_vector_array_new_data(&.{try hcExpand(&sc, a[0], try withShared(&sc, m, ly, a[3], ro), &sp)}, 1);
                },
                // `ffn_post` split at the shared expert's down projection. The FFN's
                // normed input -> the shared expert's output.
                .ffn_shared => res.* = mlx.mlx_vector_array_new_data(&.{try shared(&sc, m, ly, a[0])}, 1),
                // the new stream, the FFN's post and comb, a source's routed sum and the shared expert's output -> the new
                // stream
                .ffn_post_shared => {
                    const sp: Split = .{ .pre = none, .post = a[1], .comb = a[2] };
                    res.* = mlx.mlx_vector_array_new_data(&.{try hcExpand(&sc, a[0], try addShared(&sc, m, a[3], a[4]), &sp)}, 1);
                },
            }
        }
    };
}

/// Point `slot` at `x` (a new handle), releasing what it held.
fn hold(slot: *A, x: A) void {
    if (slot.ctx == x.ctx) return;
    var o = mlx.mlx_array_new();
    if (x.ctx != null) _ = mlx.mlx_array_set(&o, x) else {
        _ = mlx.mlx_array_free(o);
        o = none;
    }
    if (slot.ctx != null) _ = mlx.mlx_array_free(slot.*);
    slot.* = o;
}

fn appendLayerState(gpa: std.mem.Allocator, ev: *std.ArrayList(A), ls: *const LState) !void {
    try ev.append(gpa, ls.win.buf);
    if (ls.comp) |r| if (r.buf.ctx != null) try ev.append(gpa, r.buf);
    if (ls.idx_k) |r| if (r.buf.ctx != null) try ev.append(gpa, r.buf);
    if (ls.pend_kv.ctx != null) try ev.append(gpa, ls.pend_kv);
    if (ls.pend_gate.ctx != null) try ev.append(gpa, ls.pend_gate);
}

/// A fresh request: drop the old state and prefill `ids`.
pub fn prefill(m: *Dsv41Model, gpa: std.mem.Allocator, ids: []const u32, vision: ?VisionRows) !A {
    try reset(m, gpa);
    return extendResumable(m, gpa, ids, vision);
}

/// A fresh request's empty state.
pub fn reset(m: *Dsv41Model, gpa: std.mem.Allocator) !void {
    var fresh = try initState(m, gpa);
    if (m.dec_state) |*st| {
        fresh.snap_at = st.snap_at;
        fresh.snap_ids = st.snap_ids;
        fresh.snap_vision_key = st.snap_vision_key;
        st.snap_ids = &.{};
        st.deinit();
        tpFree(m, m.state_gen);
    }
    newGen(m);
    m.dec_state = fresh;
}

fn newGen(m: *Dsv41Model) void {
    m.gens += 1;
    m.state_gen = m.gens;
}

/// `extend` with every row's logits (a verify block), taking the armed snapshot on the way.
pub fn extendAllResumable(m: *Dsv41Model, gpa: std.mem.Allocator, ids: []const u32) !A {
    try snapshotIfDue(m);
    const st = &m.dec_state.?;
    if (st.snap_at) |at| if (at > st.n and at < st.n + ids.len) {
        const k = at - st.n;
        const head = try extend(m, gpa, st, ids[0..k], .all);
        defer _ = mlx.mlx_array_free(head);
        try snapshotIfDue(m);
        const tail = try extend(m, gpa, st, ids[k..], .all);
        defer _ = mlx.mlx_array_free(tail);
        var sc = Scope.init(gpa, m.s);
        defer sc.deinit();
        return sc.out(try sc.concat(&.{ head, tail }, 0));
    };
    const out = try extend(m, gpa, st, ids, .all);
    try snapshotIfDue(m);
    return out;
}

// ── prompt snapshots ────────────────────────────────────────────────────

/// Every GPU handle is retained: appends and ring writes replace handles, so a donor may grow or disappear.
pub const Snap = struct {
    gen: u64,
    /// Under a tensor split, the id the other ranks keep their copy of this snapshot under (`tpSnap`); 0: none.
    tp_id: u64 = 0,
    vision_key: u64,
    /// The state's position: `ids.len` on the host; a worker keeps no ids.
    n: usize,
    ids: []u32,
    layers: []LSnap,
    ds: []A,
    mh: A,
    hist: []u32,
    /// False: a slice (`sliceSnap`). Its global rows and index keys stop at `n`; its windows, open groups and DSpark
    /// rows are the longer run's and `rewind` rebuilds them when it is restored.
    whole: bool = true,
    /// The state's ablation when it was taken (retained), so a restore's `rewind` replays under it; null: none.
    ablation: ?abl.Ablation = null,
    /// `State.variant` when it was taken.
    variant: ?abl.Variant = .none,

    const LSnap = struct { win: A, comp: ?Rows, idx_k: ?Rows, pend_kv: A, pend_gate: A };

    pub fn deinit(self: *Snap, gpa: std.mem.Allocator) void {
        for (self.layers) |*l| {
            for ([_]A{ l.win, l.pend_kv, l.pend_gate }) |a| if (a.ctx != null) {
                _ = mlx.mlx_array_free(a);
            };
            if (l.comp) |*r| r.deinit();
            if (l.idx_k) |*r| r.deinit();
        }
        for (self.ds) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        if (self.mh.ctx != null) _ = mlx.mlx_array_free(self.mh);
        if (self.ablation) |ab| ab.deinit();
        gpa.free(self.layers);
        gpa.free(self.ds);
        gpa.free(self.hist);
        gpa.free(self.ids);
    }

    pub fn bytes(self: *const Snap) u64 {
        var n = arrayBytes(self.mh);
        for (self.layers) |l| {
            n += arrayBytes(l.win) + arrayBytes(l.pend_kv) + arrayBytes(l.pend_gate);
            if (l.comp) |r| n += arrayBytes(r.buf);
            if (l.idx_k) |r| n += arrayBytes(r.buf);
        }
        for (self.ds) |a| n += arrayBytes(a);
        return n + abl.retainedBytes(self.ablation);
    }

    pub fn clone(self: *const Snap, gpa: std.mem.Allocator) !Snap {
        const ids = try gpa.dupe(u32, self.ids);
        errdefer gpa.free(ids);
        const layers = try gpa.alloc(LSnap, self.layers.len);
        errdefer gpa.free(layers);
        const ds = try gpa.alloc(A, self.ds.len);
        errdefer gpa.free(ds);
        const hist = try gpa.dupe(u32, self.hist);
        for (layers, self.layers) |*o, l| o.* = .{
            .win = ref(l.win),
            .comp = refRows(l.comp),
            .idx_k = refRows(l.idx_k),
            .pend_kv = ref(l.pend_kv),
            .pend_gate = ref(l.pend_gate),
        };
        for (ds, self.ds) |*o, a| o.* = ref(a);
        return .{
            .gen = self.gen,
            .vision_key = self.vision_key,
            .n = self.n,
            .ids = ids,
            .layers = layers,
            .ds = ds,
            .mh = ref(self.mh),
            .hist = hist,
            .whole = self.whole,
            .ablation = abl.retain(self.ablation),
            .variant = self.variant,
        };
    }
};

/// A snapshot of the longest prefix of at most `len` tokens that `sn` restores at: `sn`'s own when it ends there,
/// else its global rows and index keys cut where every pooling group is closed, the windows left to `rewind`.
/// Null: none (past its end, nothing left, image rows, a tensor split).
pub fn sliceSnap(m: *const Dsv41Model, gpa: std.mem.Allocator, sn: *const Snap, len: usize) !?Snap {
    if (len >= sn.n) return if (len == sn.n) try sn.clone(gpa) else null;
    if (m.tp != null or m.pair != null or sn.vision_key != 0) return null;
    var group: usize = 1;
    for (m.layers[0..sn.layers.len], sn.layers) |*ly, l| if (l.comp != null) {
        group = group / std.math.gcd(group, ly.ratio) * ly.ratio;
    };
    const n = len - len % group;
    if (n == 0) return null;
    var out = try sn.clone(gpa);
    errdefer out.deinit(gpa);
    out.ids = try gpa.realloc(out.ids, n);
    out.hist = try gpa.realloc(out.hist, @min(out.hist.len, n));
    out.n = n;
    out.whole = false;
    for (out.layers, m.layers[0..out.layers.len]) |*l, *ly| {
        if (l.comp) |*r| r.used = n / ly.ratio;
        if (l.idx_k) |*r| r.used = n / ly.ratio;
        for ([_]*A{ &l.pend_kv, &l.pend_gate }) |a| hold(a, none);
    }
    return out;
}

/// The tech report's SWA bounded replay. `st` stands at `st.n` with a longer run's windows (a restored slice); the
/// last window of `ids`, the state's own tokens, is run again from its first row, which rebuilds every layer's
/// window and the DSpark stages' and leaves the global rows as they are. Approximate where the window was cut: the
/// replay's first rows attend none of the rows before them.
/// The replay runs under the ablation the snapshot was taken with (`Snap.ablation`).
pub fn rewind(m: *Dsv41Model, gpa: std.mem.Allocator, st: *State, ids: []const u32) !void {
    if (ids.len != st.n) return error.Dsv41SnapshotGeometry;
    const s = st.n -| m.cfg.sliding_window;
    if (st.hist.items.len > s) st.hist.shrinkRetainingCapacity(s);
    st.n = s;
    _ = try extendIds(m, gpa, st, .{ .host = ids[s..] }, .replay, null);
    // A disk-tier snapshot carries no ablation: its replayed windows are plain, whatever variant its entry holds.
    if (st.ablation == null and st.variant == null) st.variant = .none;
}

fn cacheSetting(h: *std.hash.Wyhash, value: anytype) void {
    switch (@typeInfo(@TypeOf(value))) {
        .float => |f| std.hash.autoHash(h, @as(@Int(.unsigned, f.bits), @bitCast(value))),
        .@"struct" => |info| inline for (info.field_names) |name| cacheSetting(h, @field(value, name)),
        .pointer => std.hash.autoHashStrat(h, value, .Deep),
        .optional => {
            std.hash.autoHash(h, value != null);
            if (value) |v| cacheSetting(h, v);
        },
        else => std.hash.autoHash(h, value),
    }
}

fn cacheLayout(m: *const Dsv41Model) !cache_codec.Layout {
    if (m.n_layers > 64) return error.Dsv41CacheGeometry;
    var h = std.hash.Wyhash.init(0x4141);
    // Hash values rather than struct padding or the model_type slice's process-local address.
    cacheSetting(&h, m.cfg);
    std.hash.autoHash(&h, .{ m.n_mtp, m.ds_block, m.span, m.moe_rows, m.ced_split, m.ced_min_skip, m.hc_tg, m.topk_tg, m.qat_off, m.attn_f16, m.head.qp });
    // Every LOSSY lever's resolved value (`levers.lossyKey`; none while all resolve lossless): a cache a lossy load
    // writes never serves a lossless one.
    if (lev.lossyKey()) |k| std.hash.autoHash(&h, k);
    var l: cache_codec.Layout = .{
        .layers = m.n_layers,
        .stages = m.n_mtp,
        .ring = try std.math.add(usize, m.cfg.sliding_window, RING_SLACK),
        .width = m.cfg.head_dim,
        .index_width = m.cfg.dsv4_index_head_dim,
        .hidden_width = try std.math.mul(usize, m.cfg.dsv4_n_dspark_target_layers, m.cfg.hidden_size),
        .dtype = m.act,
        .kv_sources = m.cfg.dsv41_kv_sources,
        .index_sources = m.cfg.dsv41_index_sources,
        .engram = m.hash != null,
        .settings = h.final(),
    };
    @memcpy(l.ratios[0..m.n_layers], m.cfg.dsv4_compress_ratios[0..m.n_layers]);
    return l;
}

pub fn snapshotImportPlan(m: *const Dsv41Model, header: []const u8) !u64 {
    const p = try cache_codec.Plan.decode(try cacheLayout(m), header);
    return p.peak;
}

fn checkSnapshotRows(r: ?Rows, expected: bool, used: usize, width: usize, dt: mlx.mlx_dtype) !void {
    if ((r != null) != expected) return error.Dsv41CacheGeometry;
    const rows = r orelse return;
    if (rows.used != used or rows.width != width or rows.dtype != dt or rows.cap < used) return error.Dsv41CacheGeometry;
}

fn snapshotPlan(m: *const Dsv41Model, sn: *const Snap) !cache_codec.Plan {
    if (sn.n != sn.ids.len) return error.Dsv41CacheBoundary;
    const l = try cacheLayout(m);
    const p = try cache_codec.Plan.init(l, sn.n, sn.vision_key);
    if (sn.layers.len != l.layers or sn.ds.len != l.stages) return error.Dsv41CacheGeometry;
    if (sn.hist.len != (if (l.engram) sn.n else @as(usize, 0))) return error.Dsv41CacheGeometry;
    for (sn.layers, 0..) |saved, i| {
        const used = if (l.source(i)) sn.n / l.ratios[i] else 0;
        try checkSnapshotRows(saved.comp, l.source(i), used, l.width, l.dtype);
        try checkSnapshotRows(saved.idx_k, l.owner(i), used, l.index_width, l.dtype);
    }
    return p;
}

fn retained(x: A) !A {
    if (x.ctx == null) return error.Dsv41CacheTensor;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_array_set(&out, x));
    return out;
}

fn snapshotTensor(m: *const Dsv41Model, sn: *const Snap, spec: cache_codec.Spec) !A {
    return switch (spec.kind) {
        .win => retained(sn.layers[spec.layer].win),
        .comp => sn.layers[spec.layer].comp.?.view(spec.rows, m.s),
        .index => sn.layers[spec.layer].idx_k.?.view(spec.rows, m.s),
        .pend_kv => retained(sn.layers[spec.layer].pend_kv),
        .pend_gate => retained(sn.layers[spec.layer].pend_gate),
        .ds => retained(sn.ds[spec.layer]),
        .mh => retained(sn.mh),
        .hist => mlx.mlx_array_new_data(sn.hist.ptr, &[_]c_int{ci(sn.hist.len)}, 1, .uint32),
    };
}

fn exportStorage(p: *const cache_codec.Plan, out: *const cache_abi.AuxExport) !usize {
    if (out.tensors == null or out.names == null or out.header == null) return error.Dsv41CacheStorage;
    if (out.tensor_cap < p.len) return error.Dsv41CacheStorage;
    var size: usize = 0;
    var buf: [40]u8 = undefined;
    for (p.specs()) |spec| size += (try spec.name(&buf)).len;
    if (out.names_cap < size) return error.Dsv41CacheStorage;
    return size;
}

pub fn exportSnapshot(m: *const Dsv41Model, sn: *const Snap, out: *cache_abi.AuxExport) !void {
    out.tensor_len = 0;
    out.names_len = 0;
    out.header_len = 0;
    // A slice is restored, never stored: its windows are not its own.
    if (!sn.whole) return error.Dsv41SnapshotSliced;
    const had_error = mlx.errorPending();
    defer mlx.dropLatchedErrorUnless(had_error);
    if (had_error) return error.Dsv41CacheMlxErrorPending;
    const p = try snapshotPlan(m, sn);
    const names_len = try exportStorage(&p, out);
    const header = try p.encode(out.header.?[0..out.header_cap]);
    errdefer {
        for (out.tensors.?[0..out.tensor_len]) |t| _ = mlx.mlx_array_free(.{ .ctx = t.array.ctx });
        out.tensor_len = 0;
    }
    var cursor: usize = 0;
    for (p.specs()) |spec| {
        var buf: [40]u8 = undefined;
        const name = try spec.name(&buf);
        @memcpy(out.names.?[cursor..][0..name.len], name);
        const x = try snapshotTensor(m, sn, spec);
        errdefer _ = mlx.mlx_array_free(x);
        try cache_codec.validateArray(spec, x);
        out.tensors.?[out.tensor_len] = .{ .name = .of(out.names.?[cursor..][0..name.len]), .array = .{ .ctx = x.ctx } };
        out.tensor_len += 1;
        cursor += name.len;
    }
    if (mlx.errorPending()) return error.MlxError;
    out.names_len = names_len;
    out.header_len = header.len;
}

fn importedRows(used: usize, width: usize, dt: mlx.mlx_dtype, s: S) !Rows {
    const cap = try cache_codec.rowCapacity(used, try std.math.add(usize, used, 1));
    var buf = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(buf);
    try mlx.check(mlx.mlx_zeros(&buf, &[_]c_int{ ci(cap), ci(width) }, 2, dt, s));
    try evalImported(buf);
    return .{ .buf = buf, .used = used, .cap = cap, .width = width, .dtype = dt };
}

fn evalImported(x: A) !void {
    try mlx.check(mlx.mlx_array_eval(x));
    if (mlx.errorPending()) return error.MlxError;
}

fn copyImported(x: A, s: S) !A {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_copy(&out, x, s));
    try evalImported(out);
    return out;
}

fn fillImportedRows(rows: *Rows, x: A, s: S) !void {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_slice_update(&out, rows.buf, x, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ ci(rows.used), ci(rows.width) }, 2, &[_]c_int{ 1, 1 }, 2, s));
    try evalImported(out);
    _ = mlx.mlx_array_free(rows.buf);
    rows.buf = out;
}

fn importTensor(sn: *Snap, spec: cache_codec.Spec, x: A, gpa: std.mem.Allocator, s: S) !void {
    switch (spec.kind) {
        .comp => try fillImportedRows(&sn.layers[spec.layer].comp.?, x, s),
        .index => try fillImportedRows(&sn.layers[spec.layer].idx_k.?, x, s),
        .hist => {
            try evalImported(x);
            const data = mlx.mlx_array_data_uint32(x) orelse return error.NoData;
            sn.hist = try gpa.dupe(u32, data[0..spec.rows]);
        },
        else => {
            const dest = switch (spec.kind) {
                .win => &sn.layers[spec.layer].win,
                .pend_kv => &sn.layers[spec.layer].pend_kv,
                .pend_gate => &sn.layers[spec.layer].pend_gate,
                .ds => &sn.ds[spec.layer],
                .mh => &sn.mh,
                else => unreachable,
            };
            dest.* = try copyImported(x, s);
        },
    }
}

/// Inputs are validated before host or GPU destinations. Copies/updates are evaluated one at a time;
/// only the padded snapshot survives, independent of the loader's arrays and the caller's storage.
pub fn importSnapshot(m: *const Dsv41Model, gpa: std.mem.Allocator, ids: []const u32, header: []const u8, arrays: []const cache_abi.AuxTensor) !*Snap {
    const had_error = mlx.errorPending();
    defer mlx.dropLatchedErrorUnless(had_error);
    if (had_error) return error.Dsv41CacheMlxErrorPending;
    const p = try cache_codec.Plan.decode(try cacheLayout(m), header);
    if (ids.len != p.n) return error.Dsv41CacheBoundary;
    for (ids) |id| if (id >= m.vocab) return error.TokenPastVocabulary;
    const order = try p.validateArrays(arrays);
    const sn = try gpa.create(Snap);
    sn.* = .{ .gen = 0, .vision_key = p.vision_key, .n = p.n, .ids = &.{}, .layers = &.{}, .ds = &.{}, .mh = none, .hist = &.{}, .variant = null };
    errdefer {
        sn.deinit(gpa);
        gpa.destroy(sn);
    }
    sn.ids = try gpa.dupe(u32, ids);
    sn.layers = try gpa.alloc(Snap.LSnap, p.layout.layers);
    for (sn.layers) |*saved| saved.* = .{ .win = none, .comp = null, .idx_k = null, .pend_kv = none, .pend_gate = none };
    sn.ds = try gpa.alloc(A, p.layout.stages);
    @memset(sn.ds, none);
    for (sn.layers, 0..) |*saved, i| {
        if (!p.layout.source(i)) continue;
        const used = p.n / p.layout.ratios[i];
        saved.comp = try importedRows(used, p.layout.width, p.layout.dtype, m.s);
        if (p.layout.owner(i)) saved.idx_k = try importedRows(used, p.layout.index_width, p.layout.dtype, m.s);
    }
    for (p.specs(), 0..) |spec, i| try importTensor(sn, spec, .{ .ctx = arrays[order[i]].array.ctx }, gpa, m.s);
    return sn;
}

fn refRows(rows: ?Rows) ?Rows {
    var r = rows orelse return null;
    r.buf = ref(r.buf);
    return r;
}

fn ref(x: A) A {
    var o = mlx.mlx_array_new();
    if (x.ctx == null) {
        _ = mlx.mlx_array_free(o);
        return none;
    }
    _ = mlx.mlx_array_set(&o, x);
    return o;
}

/// The state `prompt`'s run reaches one token short of its end is kept for
/// the next request (`snapshotIfDue`); restores the last one when it is a
/// prefix of `prompt` and returns its length (0: a cold prompt). A restore
/// always leaves a token to forward.
pub fn resumePrompt(m: *Dsv41Model, prompt: []const u32, vision_rows: ?A) !usize {
    const n = try restore(m, prompt, vision_rows);
    if (n == 0) try reset(m, m.gpa);
    try armPrompt(m, prompt, vision_rows, true);
    return n;
}

/// Arms only this live State; candidate identity covers the boundary's ids and image rows.
pub fn armPrompt(m: *Dsv41Model, prompt: []const u32, vision_rows: ?A, capture: bool) !void {
    m.dropAhead();
    m.gpa.free(m.prompt);
    m.prompt = &.{};
    m.prompt = try m.gpa.dupe(u32, prompt);
    const st = &m.dec_state.?;
    if (st.snap) |*sn| sn.deinit(st.gpa);
    st.snap = null;
    st.gpa.free(st.snap_ids);
    st.snap_ids = &.{};
    st.snap_at = null;
    st.snap_vision_key = 0;
    if (!capture or prompt.len < 2) return;
    const key = try visionKey(vision_rows, m.imageRows(prompt[0 .. prompt.len - 1]));
    const ids = try st.gpa.dupe(u32, prompt[0 .. prompt.len - 1]);
    st.snap_ids = ids;
    st.snap_at = ids.len;
    st.snap_vision_key = key;
    try snapshotIfDue(m);
    // A restored prompt can stand at its boundary already: no step will carry the snapshot to the other ranks.
    // Its position rides along: the worker's last verify chunk may still be open, standing past this one.
    if (st.snap != null) tpSnap(m, .capture, m.state_gen, st.n);
}

pub fn prefixKey(m: *const Dsv41Model, ids: []const u32, rows: ?A) !u64 {
    return visionKey(rows, m.imageRows(ids));
}

/// What a snapshot keys its images by: a hash of the first `n` soft-token rows (0 for none), `n` being the image
/// positions inside the ids it covers, so the rows of an image after them do not enter. Without rows the image
/// token is text.
pub fn visionKey(rows: ?A, n: usize) !u64 {
    if (n == 0) return 0;
    const r = rows orelse return 0;
    const d = mlx.getShape(r)[mlx.getShape(r).len - 1];
    if (n * @as(usize, @intCast(d)) > mlx.mlx_array_size(r)) return error.Dsv41VisionRowsShort;
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_reshape(&f, r, &[_]c_int{ -1, d }, 2, mlx.gpuStream()));
    try mlx.check(mlx.mlx_slice(&f, f, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ ci(n), d }, 2, &[_]c_int{ 1, 1 }, 2, mlx.gpuStream()));
    try mlx.check(mlx.mlx_astype(&f, f, .float32, mlx.gpuStream()));
    try mlx.check(mlx.mlx_array_eval(f));
    const data = mlx.mlx_array_data_float32(f) orelse return error.NoData;
    return std.hash.Wyhash.hash(0x5e1f, std.mem.sliceAsBytes(data[0..mlx.mlx_array_size(f)]));
}

fn restore(m: *Dsv41Model, prompt: []const u32, vision_rows: ?A) !usize {
    const st = if (m.dec_state) |*st| st else return 0;
    // Rows an ablation wrote (or a disk-tier entry of unknown variant) resume no request: the host resumes only
    // unablated prompts (`abl.fits`).
    switch (st.variant orelse return 0) {
        .none => {},
        .keyed, .unkeyed => return 0,
    }
    const sn = if (st.snap) |*sn| sn else return 0;
    if (sn.gen != m.state_gen or sn.ids.len >= prompt.len or !std.mem.eql(u32, sn.ids, prompt[0..sn.ids.len])) return 0;
    if (sn.vision_key != try visionKey(vision_rows, m.imageRows(sn.ids))) return 0;
    try applySnap(st, sn);
    return st.n;
}

/// Worker: rewinds to its snapshot at `n`, where the host restored its own.
fn restoreAt(m: *Dsv41Model, n: usize) !bool {
    const st = if (m.dec_state) |*st| st else return false;
    const sn = if (st.snap) |*sn| sn else return false;
    if (sn.gen != m.state_gen or sn.n != n) return false;
    try applySnap(st, sn);
    return true;
}

fn applySnap(st: *State, sn: *const Snap) !void {
    st.dropVerify();
    for (st.layers, sn.layers) |*l, s| {
        hold(&l.win.buf, s.win);
        if (l.comp) |*r| r.deinit();
        if (l.idx_k) |*r| r.deinit();
        l.comp = refRows(s.comp);
        l.idx_k = refRows(s.idx_k);
        hold(&l.pend_kv, s.pend_kv);
        hold(&l.pend_gate, s.pend_gate);
    }
    for (st.ds, sn.ds) |*r, b| hold(&r.buf, b);
    hold(&st.mh, sn.mh);
    st.hist.clearRetainingCapacity();
    try st.hist.appendSlice(st.gpa, sn.hist);
    st.n = sn.n;
    st.decoder_stale = false;
}

/// Constructs the full replacement before the caller installs it in a slot.
pub fn stateFromSnapshot(m: *const Dsv41Model, gpa: std.mem.Allocator, sn: *const Snap) !State {
    if (sn.layers.len != m.n_layers or sn.ds.len != m.n_mtp) return error.Dsv41SnapshotGeometry;
    const layers = try gpa.alloc(LState, sn.layers.len);
    errdefer gpa.free(layers);
    const ds = try gpa.alloc(Ring, sn.ds.len);
    errdefer gpa.free(ds);
    var hist: std.ArrayList(u32) = .empty;
    errdefer hist.deinit(gpa);
    try hist.appendSlice(gpa, sn.hist);
    for (layers, sn.layers) |*l, saved| l.* = .{
        .win = .{ .buf = ref(saved.win), .cap = dim(saved.win, 0), .width = dim(saved.win, 1) },
        .comp = refRows(saved.comp),
        .idx_k = refRows(saved.idx_k),
        .pend_kv = ref(saved.pend_kv),
        .pend_gate = ref(saved.pend_gate),
    };
    for (ds, sn.ds) |*r, saved| r.* = .{ .buf = ref(saved), .cap = dim(saved, 0), .width = dim(saved, 1) };
    return .{ .gpa = gpa, .n = sn.n, .layers = layers, .ds = ds, .hist = hist, .mh = ref(sn.mh), .ablation = abl.retain(sn.ablation), .variant = sn.variant };
}

/// Takes the armed snapshot once the state stands at its position.
fn snapshotIfDue(m: *Dsv41Model) !void {
    const st = if (m.dec_state) |*st| st else return;
    return snapshotStateIfDue(st, m.state_gen);
}

pub fn snapshotStateIfDue(st: *State, gen: u64) !void {
    const at = st.snap_at orelse return;
    if (st.n != at) return;
    const layers = try st.gpa.alloc(Snap.LSnap, st.layers.len);
    errdefer st.gpa.free(layers);
    const ds = try st.gpa.alloc(A, st.ds.len);
    errdefer st.gpa.free(ds);
    const hist = try st.gpa.dupe(u32, st.hist.items);
    for (layers, st.layers) |*o, *l| o.* = .{
        .win = ref(l.win.buf),
        .comp = refRows(l.comp),
        .idx_k = refRows(l.idx_k),
        .pend_kv = ref(l.pend_kv),
        .pend_gate = ref(l.pend_gate),
    };
    for (ds, st.ds) |*o, r| o.* = ref(r.buf);
    if (st.snap) |*old| old.deinit(st.gpa);
    st.snap = .{
        .gen = gen,
        .vision_key = st.snap_vision_key,
        .n = st.n,
        .ids = st.snap_ids,
        .layers = layers,
        .ds = ds,
        .mh = ref(st.mh),
        .hist = hist,
        .ablation = abl.retain(st.ablation),
        .variant = st.variant,
    };
    st.snap_ids = &.{};
    st.snap_at = null;
}

/// The capture an unfinished prompt leaves: the state where its last forwarded chunk ended, keyed by the armed ids up
/// to there, so an abandoned prefill resumes instead of starting over. Nothing when no capture is armed, nothing
/// was forwarded, decoder window rings are stale from `.encode`, or an image of the prompt lies past that point.
pub fn snapshotStateAtChunk(m: *const Dsv41Model, st: *State, gen: u64) !void {
    const at = st.snap_at orelse return;
    if (st.snap != null or st.n == 0 or st.n >= at or st.decoder_stale) return;
    if (m.imageRows(st.snap_ids[0..st.n]) != m.imageRows(st.snap_ids)) return;
    const ids = try st.gpa.dupe(u32, st.snap_ids[0..st.n]);
    st.gpa.free(st.snap_ids);
    st.snap_ids = ids;
    st.snap_at = st.n;
    try snapshotStateIfDue(st, gen);
}

fn canEncodeChunk(m: *const Dsv41Model, st: *const State, ids: []const u32, vision: ?VisionRows, rem_hint: ?usize) bool {
    if (m.ced_split == null or m.pair != null or m.tp != null) return false;
    if (st.verify != null or m.trace != null or vision != null or !cedEnabled()) return false;
    const min_chunk = m.cfg.sliding_window + m.ced_min_skip;
    if (ids.len < min_chunk) return false;
    if (st.snap_at) |at| if (at < st.n + ids.len + min_chunk) return false;
    if (m.prompt.len >= st.n + ids.len and std.mem.eql(u32, ids, m.prompt[st.n..][0..ids.len])) {
        const rem = m.prompt.len - (st.n + ids.len);
        return rem > min_chunk;
    }
    if (rem_hint) |rem| return rem >= min_chunk;
    return false;
}

/// Non-final prompt chunk when the caller needs no logits: skips decoder layers `[ced_split..n_layers)` and head
/// via `Want.encode` whenever all safety invariants hold (preserving `extendCold`'s `leadRows` split on cold chunks
/// with Engram so SSD read-ahead still overlaps chunk 0), falling back to `extendResumable` otherwise.
pub fn extendEncodeResumable(m: *Dsv41Model, gpa: std.mem.Allocator, ids: []const u32, vision: ?VisionRows, rem_hint: ?usize) !A {
    try snapshotIfDue(m);
    const st = &m.dec_state.?;
    if (canEncodeChunk(m, st, ids, vision, rem_hint)) {
        return extendCold(m, gpa, st, ids, .encode, vision);
    }
    return extendResumable(m, gpa, ids, vision);
}

/// A prompt chunk of at least `LEAD_MIN` rows whose Engram rows nothing read ahead sends its first half ahead of the
/// rest (0: the chunk runs whole): the drive reads the rest behind it, where the whole chunk holds the GPU at the first
/// Engram layer until its last row is read. A narrower lead feeds the matrix units too few rows an expert.
pub fn leadRows(L: usize, read_ahead: bool) usize {
    return if (read_ahead or L < LEAD_MIN) 0 else L / 2 / SPAN * SPAN;
}
const LEAD_MIN: usize = 4096;
/// `MLX_SERVE_DSV41_PF_PASS_SIZE`'s engaged line, once a process.
var pass_logged = std.atomic.Value(bool).init(false);

/// `extendIds` of a prompt chunk for `want` (`.last` or `.encode`), its lead (`leadRows`) run first without the
/// decoder's replay, which the rest of the chunk makes at its own end when `want == .last`.
fn extendCold(m: *Dsv41Model, gpa: std.mem.Allocator, st: *State, ids: []const u32, want: Want, vision: ?VisionRows) !A {
    const whole = m.engrams.len == 0 or m.pair != null or m.tp != null or m.streamed != null or m.trace != null or
        m.ced_split == null or st.verify != null or !cedEnabled();
    // `MLX_SERVE_DSV41_PF_PASS_SIZE` with every Engram table held: nothing to read ahead of, one pass.
    const lead = if (whole) 0 else leadRows(ids.len, m.pass_no_lead or if (m.ahead) |a| a.covers(st.n, ids.len) else false);
    if (m.pass_plan and ids.len >= LEAD_MIN and !pass_logged.swap(true, .monotonic))
        log.info(lev.line(.PF_PASS_SIZE) ++ ": a {d}-row prompt chunk, {s}, one MoE call a pass\n", .{ ids.len, if (lead == 0) "one pass" else "a lead and its rest" });
    if (lead == 0) return extendIds(m, gpa, st, .{ .host = ids }, want, vision);
    defer m.next_rows = null;
    m.next_rows = ids.len - lead;
    _ = try extendIds(m, gpa, st, .{ .host = ids[0..lead] }, .encode, vision);
    var rest = vision;
    if (rest) |*v| v.offset += std.mem.count(u32, ids[0..lead], &.{m.cfg.image_token_id});
    // The prompt's next chunk is expected as wide as this whole one, not as its rest.
    m.next_rows = ids.len;
    return extendIds(m, gpa, st, .{ .host = ids[lead..] }, want, rest);
}

/// `extend` that takes the armed snapshot on the way: a chunk crossing its
/// position runs as two.
/// One decode token still on the GPU (`Ids.gpu`), where `extendResumable` takes host ids.
pub fn extendResumableGpu(m: *Dsv41Model, gpa: std.mem.Allocator, tok: A) !A {
    try snapshotIfDue(m);
    if (m.dec_state.?.decoder_stale) return error.Dsv41DecodeOnStaleState;
    const out = try extendIds(m, gpa, &m.dec_state.?, .{ .gpu = tok }, .last, null);
    try snapshotIfDue(m);
    return out;
}

pub fn extendResumable(m: *Dsv41Model, gpa: std.mem.Allocator, ids: []const u32, vision: ?VisionRows) !A {
    try snapshotIfDue(m);
    const st = &m.dec_state.?;
    if (st.snap_at) |at| if (at > st.n and at < st.n + ids.len) {
        const k = at - st.n;
        const head = try extendCold(m, gpa, st, ids[0..k], .last, vision);
        _ = mlx.mlx_array_free(head);
        try snapshotIfDue(m);
        // The tail's rows follow the head's.
        var rest = vision;
        if (rest) |*v| v.offset += std.mem.count(u32, ids[0..k], &.{m.cfg.image_token_id});
        return extendIds(m, gpa, st, .{ .host = ids[k..] }, .last, rest);
    };
    const out = try extendCold(m, gpa, st, ids, .last, vision);
    try snapshotIfDue(m);
    return out;
}

/// Each of `states` (identities `gens`, for their snapshots) advanced by its own rows `chunks[k]` as one batch: the
/// hyper-connection mixes, norms and FFN run over every row, attention per state at its own position. A plain batch
/// is one decode token a state; with `verify` each chunk is a DSpark verify `[t1, drafts…]` (`dsparkBeginWith`'s
/// rollback anchors, kept by `finishVerify`). Returns every row's `[R, V]` f32 logits, state by state (caller frees).
pub fn extendBatched(m: *Dsv41Model, gpa: std.mem.Allocator, states: []const *State, gens: []const u64, chunks: []const []const u32, verify: bool) !A {
    const N = chunks.len;
    if (N == 0 or N > region_rows or states.len != N or gens.len != N) return error.Dsv41BatchUnsupported;
    for (states, 0..) |st, k| for (states[0..k]) |o| if (o == st) return error.Dsv41BatchUnsupported;
    if (agreed(states)) return extendBatchedUnder(m, gpa, states, gens, chunks, verify, states[0].ablation);
    // States under different ablations run one at a time, each under its own: the same rows' logits, state by state.
    const parts = try gpa.alloc(A, N);
    defer gpa.free(parts);
    var done: usize = 0;
    defer for (parts[0..done]) |part| {
        _ = mlx.mlx_array_free(part);
    };
    errdefer if (verify) for (states) |st| st.dropVerify();
    for (0..N) |k| {
        parts[k] = try extendBatchedUnder(m, gpa, states[k..][0..1], gens[k..][0..1], chunks[k..][0..1], verify, states[k].ablation);
        done += 1;
    }
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    return sc.out(try sc.concat(parts, 0));
}

/// Whether `states` ablate alike (`abl.same`): one batch runs them under one ablation.
fn agreed(states: []const *State) bool {
    if (states.len < 2) return true;
    for (states[1..]) |st| if (!abl.same(states[0].ablation, st.ablation)) return false;
    return true;
}

/// `extendBatched` of states that ablate alike, under their `ablation`.
fn extendBatchedUnder(m: *Dsv41Model, gpa: std.mem.Allocator, states: []const *State, gens: []const u64, chunks: []const []const u32, verify: bool, ablation: ?abl.Ablation) !A {
    const ablation_was = m.ablation;
    m.ablation = ablation;
    defer m.ablation = ablation_was;
    const c = &m.cfg;
    const N = chunks.len;
    if (N == 0 or N > region_rows or states.len != N or gens.len != N or m.pair != null or m.streamed != null) return error.Dsv41BatchUnsupported;
    const offs = try gpa.alloc(usize, N + 1);
    defer gpa.free(offs);
    offs[0] = 0;
    for (chunks, 0..) |ch, k| {
        if (ch.len == 0 or ch.len > VERIFY_MAX_DRAFTS + 1 or (!verify and ch.len != 1)) return error.Dsv41BatchUnsupported;
        for (ch) |t| if (t >= m.vocab) return error.TokenPastVocabulary;
        offs[k + 1] = offs[k] + ch.len;
    }
    const R = offs[N];
    for (states, 0..) |st, k| for (states[0..k]) |o| if (o == st) return error.Dsv41BatchUnsupported;
    for (states, gens) |st, g| {
        if (st.verify != null) return error.Dsv41BatchUnsupported;
        if (st.decoder_stale) return error.Dsv41DecodeOnStaleState;
        try snapshotStateIfDue(st, g);
    }
    if (verify) for (states, 0..) |st, k| armVerify(st, m.n_layers) catch |e| {
        for (states[0..k]) |s| s.dropVerify();
        return e;
    };
    errdefer if (verify) for (states) |st| st.dropVerify();
    if (m.tp) |t| if (t.rank == 0) {
        var p0s: [region_rows]usize = undefined;
        for (states, p0s[0..N]) |st, *p| p.* = st.n;
        const batch = clusterHooks().tp_batch orelse return error.DsvTpNotJoined;
        try batch(gens, p0s[0..N], chunks, verify);
    };
    const targets: usize = if (m.n_mtp > 0) c.dsv4_n_dspark_target_layers else 0;
    // Each state's Engram row ids off its own look-back, laid out by row as one chunk's.
    const ncols: usize = if (m.hash) |*hs| hs.cols() else 0;
    const eng_ids = try gpa.alloc(u32, R * m.engrams.len * ncols);
    defer gpa.free(eng_ids);
    if (m.hash != null) {
        var at: usize = 0;
        for (states, chunks) |st, ch| {
            const mine = try engramIds(m, gpa, st, ch, false);
            defer gpa.free(mine);
            @memcpy(eng_ids[at..][0..mine.len], mine);
            at += mine.len;
        }
    }
    // Every state's Engram rows come off the SSD on a thread while the layers before them run: grid k is state k's.
    var prefetch: ?*engram.Prefetch = null;
    defer if (prefetch) |pf| pf.finish();
    if (m.engrams.len > 0 and m.hash != null) {
        const per_row = m.engrams.len * ncols;
        var specs: [region_rows]engram.Prefetch.Spec = undefined;
        var widest: usize = 0;
        for (chunks, 0..) |ch, k| {
            specs[k] = .{ .at = k, .len = ch.len, .ids = eng_ids[offs[k] * per_row ..][0 .. ch.len * per_row] };
            widest = @max(widest, ch.len);
        }
        var tables: [8]*const engram.Table = undefined;
        for (m.engrams, tables[0..m.engrams.len]) |*e, *t| t.* = &e.table;
        prefetch = try engram.Prefetch.startBatch(gpa, tables[0..m.engrams.len], specs[0..N], ncols, widest);
    }
    const held = try gpa.alloc(A, N * (4 + targets));
    defer {
        for (held) |x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(x);
        };
        gpa.free(held);
    }
    @memset(held, none);
    var sp = spansOf(held, N, targets, 1, R, 0);
    sp.offs = offs;
    sp.eng_ids = eng_ids;
    sp.ncols = ncols;
    sp.prefetch = prefetch;
    {
        var sc = Scope.init(gpa, m.s);
        defer sc.deinit();
        const all = try gpa.alloc(u32, R);
        defer gpa.free(all);
        for (chunks, 0..) |ch, k| @memcpy(all[offs[k]..offs[k + 1]], ch);
        const emb = try abl.ablate(&sc, m, try embedIds(m, &sc, all, m.act));
        for (0..N) |k| {
            const lo, const hi = sp.bounds(k);
            hold(&sp.xs[k], try sc.broadcast(try sc.expand(try sc.slice(emb, 0, lo, hi), 1), &.{ ci(hi - lo), ci(c.dsv4_hc_mult), ci(c.hidden_size) }));
            hold(&sp.pres[k], try onehotPre(&sc, m, hi - lo));
        }
    }
    for (0..m.n_layers) |li| {
        try batchedLayer(m, gpa, states, &sp, li);
        if (li + 1 == m.n_layers) break;
        // As a solo decode step: hand each layer to the GPU as it is built.
        var ev: std.ArrayList(A) = .empty;
        defer ev.deinit(gpa);
        for (held) |x| if (x.ctx != null) try ev.append(gpa, x);
        for (states) |st| try appendLayerState(gpa, &ev, &st.layers[li]);
        const vec = mlx.mlx_vector_array_new_data(ev.items.ptr, ev.items.len);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_async_eval(vec));
    }
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    if (m.n_mtp > 0) for (states, 0..) |st, k| {
        const mh = try sc.concat(sp.mh[k * targets ..][0..targets], -1);
        if (verify) st.verify.?.mh = sc.out(mh) else try commitMain(&sc, m, st, mh, st.n);
    };
    for (states, chunks) |st, ch| st.n += ch.len;
    const rows = try gpa.alloc(A, N);
    defer gpa.free(rows);
    for (rows, 0..) |*h, k| h.* = try hcCollapse(&sc, sp.xs[k], sp.pres[k]);
    const logits = try headLogits(&sc, m, try sc.concat(rows, 0), false);
    var ev: std.ArrayList(A) = .empty;
    defer ev.deinit(gpa);
    try ev.append(gpa, logits);
    for (states) |st| {
        for (st.layers) |*ls| try appendLayerState(gpa, &ev, ls);
        for (st.ds) |r| try ev.append(gpa, r.buf);
    }
    const vec = mlx.mlx_vector_array_new_data(ev.items.ptr, ev.items.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_async_eval(vec));
    if (!verify) for (states, gens) |st, g| try snapshotStateIfDue(st, g);
    return sc.out(logits);
}

/// Layer `li` of `extendBatched`: the compiled stretches over every state's rows, attention per state.
fn batchedLayer(m: *Dsv41Model, gpa: std.mem.Allocator, states: []const *State, sp: *const Spans, li: usize) !void {
    const N = sp.xs.len;
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    const parts = try gpa.alloc(A, N);
    defer gpa.free(parts);
    for (parts, 0..) |*p, k| p.* = try spanIn(&sc, m, gpa, sp, li, k);
    if (m.tp != null and try batchedFused(&sc, m, states, sp, li, parts)) return;
    if (li >= m.regions.len or !compiledAt(m, sp.L)) {
        // No compiled stretch at this width: each state's block alone.
        for (parts, states, 0..) |x, st, k| {
            var sh: Shared = .{ .topk = sp.topks[k], .cand = sp.cands[k] };
            var pre = sp.pres[k];
            const y = try block(&sc, m, st, li, x, &pre, st.n, &sh);
            hold(&sp.xs[k], y);
            hold(&sp.pres[k], pre);
            hold(&sp.topks[k], sh.topk);
            hold(&sp.cands[k], sh.cand);
        }
        return;
    }
    const x = try sc.concat(parts, 0);
    var a: [4]A = undefined; // the attention's pre, post, comb; its input
    try runRegion(&sc, m, li, .attn_in, &.{ x, try sc.concat(sp.pres, 0) }, &a);
    // The projections read their weights once for every state's rows; the rope, the state and the attention are each
    // state's own.
    var q: [3]A = undefined; // query heads, window rows, query latents
    try runRegion(&sc, m, li, .q_rows, &.{a[3]}, &q);
    const heads = try gpa.alloc(A, N);
    defer gpa.free(heads);
    for (heads, states, 0..) |*o, st, k| {
        var ssc = Scope.init(gpa, m.s);
        defer ssc.deinit();
        const lo, const hi = sp.bounds(k);
        var sh: Shared = .{ .topk = sp.topks[k], .cand = sp.cands[k] };
        const rows: Proj = .{ .q = try ssc.slice(q[0], 0, lo, hi), .kv = try ssc.slice(q[1], 0, lo, hi), .qr = try ssc.slice(q[2], 0, lo, hi) };
        const pj = try ropeProj(&ssc, m, &m.layers[li], ropeFor(m, li).fwd, rows, try ssc.i(ci(st.n)));
        o.* = try sc.keep(ssc.out(try attentionHeads(&ssc, m, st, li, try ssc.slice(a[3], 0, lo, hi), st.n, &sh, pj)));
        hold(&sp.topks[k], sh.topk);
        hold(&sp.cands[k], sh.cand);
    }
    var ao: [1]A = undefined;
    try runRegion(&sc, m, li, .attn_out, &.{try sc.concat(heads, 0)}, &ao);
    var o: [2]A = undefined; // the new stream, the FFN's mix
    if (m.tp != null) {
        o[0] = try tpFfn(&sc, m, li, x, try tpSum(&sc, m, ao[0]), &.{ .pre = a[0], .post = a[1], .comb = a[2] }, &o[1]);
    } else o[0] = try ffnStretch(&sc, m, li, x, try abl.ablate(&sc, m, ao[0]), &.{ .pre = a[0], .post = a[1], .comb = a[2] }, &o[1]);
    for (0..N) |k| {
        const lo, const hi = sp.bounds(k);
        hold(&sp.xs[k], try sc.slice(o[0], 0, lo, hi));
        hold(&sp.pres[k], try sc.slice(o[1], 0, lo, hi));
    }
}

/// A tensor split's `batchedLayer` on the fused decode kernels, false (before any state moves) where they decline: the
/// projections over every state's rows in one launch each, rows roped at their own state's positions; each state's
/// window, compressor, indexer and attention its own. Without NAX only (the attention there is the split kernel).
fn batchedFused(sc: *Scope, m: *Dsv41Model, states: []const *State, sp: *const Spans, li: usize, parts: []const A) !bool {
    const kp = &(m.dec.in_proj orelse return false);
    const kq = m.dec.wq_b orelse return false;
    if (m.dec.attn != null or sp.L > dkern.max_rows or li >= m.regions.len or m.streamed != null) return false;
    const ly = &m.layers[li];
    const x = try sc.concat(parts, 0);
    const a = try dkern.in_proj.run(sc, kp, m, ly, x, try sc.concat(sp.pres, 0)) orelse return false;
    var pos: [dkern.max_rows]i32 = undefined;
    for (states, 0..) |st, k| {
        const lo, const hi = sp.bounds(k);
        for (pos[lo..hi], 0..) |*o, r| o.* = @intCast(st.n + r);
    }
    const w = try dkern.wq_b.run(sc, m, kq, ly, li, a.qa, a.kv, a.z, try sc.ints(pos[0..sp.L], &.{ci(sp.L)})) orelse return false;
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(m.cfg.head_dim)));
    const inv = ropeFor(m, li).inv;
    var heads: [dkern.max_rows]A = undefined;
    for (states, 0..) |st, k| {
        const lo, const hi = sp.bounds(k);
        const p0 = st.n;
        const ls = &st.layers[li];
        try ls.win.write(try sc.slice(w.kv_row, 0, lo, hi), p0, sc.s);
        var comp_rows = none;
        var sh: Shared = .{ .topk = sp.topks[k], .cand = sp.cands[k] };
        if (ly.ratio > 0) {
            const clen = (p0 + hi - lo) / ly.ratio;
            if (ly.comp) |*cw| {
                const rows = try sc.slice(a.comp.?, 0, lo, hi);
                if (!try compressFused(sc, m, st, li, rows, p0)) try compressFrom(sc, m, st, li, cw, rows, p0);
            }
            if (ly.idx) |_| sh.topk = if (clen == 0) none else try indexerQ(sc, m, st, li, try sc.slice(a.iw.?, 0, lo, hi), try sc.slice(w.q_idx.?, 0, lo, hi), p0, &sh);
            if (clen > 0 and sh.topk.ctx != null) comp_rows = try sc.keep(try st.layers[m.latest(li, Dsv41Model.isKvSource)].comp.?.view(clen, sc.s));
        }
        heads[k] = try attnDecode(sc, m, ly, try sc.slice(w.q, 0, lo, hi), ls.win, comp_rows, sh.topk, p0, scale, inv);
        hold(&sp.topks[k], sh.topk);
        hold(&sp.cands[k], sh.cand);
    }
    var ao: [1]A = undefined;
    try runRegion(sc, m, li, .attn_out, &.{try sc.concat(heads[0..states.len], 0)}, &ao);
    var pre = none;
    const y = try tpFfn(sc, m, li, x, try tpSum(sc, m, ao[0]), &w.sa, &pre);
    for (0..states.len) |k| {
        const lo, const hi = sp.bounds(k);
        hold(&sp.xs[k], try sc.slice(y, 0, lo, hi));
        hold(&sp.pres[k], try sc.slice(pre, 0, lo, hi));
    }
    return true;
}

// ── DSpark ──────────────────────────────────────────────────────────────

/// Each stage's window rows for committed positions [p0, p0 + n): the main
/// stream `main_norm(main_proj(hidden))` through the stage's own kv path.
fn commitMain(sc: *Scope, m: *Dsv41Model, st: *State, mh: A, p0: usize) !void {
    if (m.dspark == null) return;
    const n = dim(mh, 0);
    if (st.mh.ctx != null) _ = mlx.mlx_array_free(st.mh);
    st.mh = sc.out(try sc.slice(mh, 0, n - 1, n));
    try commitRows(sc, m, st, mh, p0);
}

/// `commitMain`'s window rows alone: `st.mh` is left as it is.
fn commitRows(sc: *Scope, m: *Dsv41Model, st: *State, mh: A, p0: usize) !void {
    const ds = &(m.dspark orelse return);
    const main_x = try sc.rms(try ds.main_proj.apply(sc, mh), ds.main_norm, m.cfg.rms_norm_eps);
    for (st.ds, 0..) |*ring, si| {
        const st_ly = &m.layers[m.n_layers + si];
        const kv = try kvRow(sc, m, st_ly, m.rope_plain.fwd, try st_ly.wkv.apply(sc, main_x), try sc.i(ci(p0)));
        try ring.write(kv, p0, sc.s);
    }
}

/// A stage's attention heads for one state's draft rows at [p0, p0 + B) from their projections `rows` (made over every
/// state's rows), inverse-roped for `attnOutRoped`: every row sees the stage's window of committed main rows and every
/// draft row.
fn dsparkHeads(sc: *Scope, m: *Dsv41Model, ly: *const Layer, rows: Proj, main_keys: A, pos: A) !A {
    const pj = try ropeProj(sc, m, ly, m.rope_plain.fwd, rows, pos);
    return dsparkHeadsAt(sc, m, ly, pj.q, pj.kv, main_keys, pos);
}

/// `dsparkHeads` from the draft rows' roped heads `q` and their window rows `kv` (normed, roped, round-tripped); `pos`
/// the first row's position (an int32 scalar).
fn dsparkHeadsAt(sc: *Scope, m: *Dsv41Model, ly: *const Layer, q: A, kv: A, main_keys: A, pos: A) !A {
    const hd = m.cfg.head_dim;
    const keys = try sc.astype(try sc.concat(&.{ main_keys, kv }, 0), .float32);
    const qf = try sc.astype(q, .float32);
    const logits = try sc.mul(try sc.matmul(qf, try sc.t2(keys)), try sc.f(1.0 / @sqrt(@as(f32, @floatFromInt(hd)))));
    const mx = try sc.op2(mlx.mlx_maximum, try sc.max(logits, -1, true), ly.sink);
    const p = try sc.op1(mlx.mlx_exp, try sc.sub(logits, mx));
    const denom = try sc.add(try sc.sum(p, -1, true), try sc.op1(mlx.mlx_exp, try sc.sub(ly.sink, mx)));
    const o = try sc.astype(try sc.div(try sc.matmul(p, keys), denom), m.act);
    return ropeTail(sc, m, o, m.rope_plain.inv, pos, 1.0);
}

pub const DsparkDraft = dsv4.DsparkDraft;
pub const DsparkRound = dsv4.DsparkRound;
pub const DsparkPhases = dsv4.DsparkPhases;

/// The draft for the block at [n, n + B): `[t1, noise…]` through the stages,
/// the last stage's collapse, the trunk head over its norm, then the Markov
/// bigram bias chained position by position on the GPU (greedy), and the
/// confidence head's logit per position; it truncates the block only when a threshold is set.
pub fn dsparkDraft(m: *Dsv41Model, gpa: std.mem.Allocator, st: *State, t1: u32) !DsparkDraft {
    // `MLX_SERVE_DSV41_SPEC_SYNC`: the draft the last round queued, when it is this one.
    if (m.ds_next) |*a| {
        if (a.st == st and draftAheadFits(m, st, a, t1)) {
            defer {
                a.deinit();
                m.ds_next = null;
            }
            _ = sync_collects.fetchAdd(1, .monotonic);
            m.ds_shift_ns -= @intCast(a.launch_ns);
            if (a.eng_rows > 0) {
                m.dropEngNext();
                m.eng_next = .{ .kv = a.eng, .rows = a.eng_rows, .n = a.n };
                a.eng = @splat(none);
                a.eng_rows = 0;
                _ = eng_ahead_taken.fetchAdd(1, .monotonic);
            }
            return dsparkDraftCollect(m, gpa, a);
        }
        m.dropNext();
    }
    const t0 = monoUs();
    defer m.ds_draft_ns = @intCast((monoUs() - t0) * 1000);
    return draftRows(m, gpa, st, t1, false);
}

/// a draft launched ahead of its round
/// (`dsparkDraftLaunch`), its graph built from the state as it stood and handed to the GPU, read by
/// `dsparkDraftCollect`: the token and position it drafts from, the state's generation, and `draftRows`' three outputs
/// (held handles).
pub const DraftAhead = struct {
    t1: u32,
    n: usize,
    gen: u64,
    want_conf: bool,
    ev: [3]A = .{ none, none, none },
    launch_ns: u64 = 0,
    /// The state it drafts on (`ds_next`'s; null: any).
    st: ?*const State = null,
    /// `MLX_SERVE_DSV41_SPEC_ENGRAM_AHEAD`: each Engram layer's kv over the verify rows [t1, the drafts] (`eng_rows`
    /// of them), queued behind the draft (`engAheadLaunch`).
    eng: [engram.MAX_LAYERS]A = @splat(none),
    eng_rows: usize = 0,
    pub fn deinit(self: *DraftAhead) void {
        for (&self.ev) |*x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(x.*);
            x.* = none;
        };
        for (&self.eng) |*x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(x.*);
            x.* = none;
        };
    }
};

/// `MLX_SERVE_DSV41_SPEC_ENGRAM_AHEAD`'s kv for the verify at position `n`: `rows` rows of each Engram layer's wkv
/// over [t1, the drafts], the verify's first `L` rows taking its first `L`.
pub const EngNext = struct { kv: [engram.MAX_LAYERS]A, rows: usize, n: usize };

/// The verify rows the kv is made for: MLX runs an mxfp8 wkv of 2..5 rows on `qmv_wide`, whose every row is the same
/// words at any row count, and 6 rows on the matrix units (`qmv_mma`), whose rows are other words; a 6-row verify (and
/// a one-row one, on `qmv`) keeps its own wkv.
pub const eng_ahead_rows = 5;

pub fn engAheadOn() bool {
    return lev.onUnlessZero(.SPEC_ENGRAM_AHEAD);
}
var eng_ahead_logged = std.atomic.Value(bool).init(false);
/// `MLX_SERVE_DSV41_SPEC_ENGRAM_AHEAD`'s verifies served (the tests' engagement count).
pub var eng_ahead_served = std.atomic.Value(usize).init(0);
/// Its kv launched behind a draft, and taken up with that draft by its round (the tests' counts).
pub var eng_ahead_launched = std.atomic.Value(usize).init(0);
pub var eng_ahead_taken = std.atomic.Value(usize).init(0);

/// Whether the next verify's Engram kv can be made ahead: every Engram table wrapped on the GPU with its hash's
/// constants there (`ENGRAM_GPU_IDS`' tables), a resident wkv, no fused or exact Engram write (those keep theirs).
fn engAheadServes(m: *const Dsv41Model) bool {
    return engAheadWhyNot(m) == null;
}

/// Why `engAheadServes` declines, or null.
fn engAheadWhyNot(m: *const Dsv41Model) ?[]const u8 {
    if (m.engrams.len == 0) return "no Engram layer";
    if (m.hash == null) return "no Engram hash";
    if (m.engram_ids == null) return "no GPU hash constants (MLX_SERVE_DSV41_ENGRAM_GPU_IDS off at load)";
    if (kernelAt(m, .engram, 2, true) != .rows) return "the exact verify (each row's plain-step Engram write)";
    if (m.act != .bfloat16 or !mlx.streamIsGpu(m.s)) return "not bf16 on the GPU";
    for (m.engrams) |*e| if (e.gpu == null or e.wkv.ext != null or (e.table.bits != 4 and e.table.bits != 8)) return "an Engram table not wrapped on the GPU, or its wkv not resident";
    return null;
}

/// `MLX_SERVE_DSV41_SPEC_ENGRAM_AHEAD`: the verify rows [t1, the drafts `a.ev[0]`] of the draft `a` queued for
/// position `a.n` hashed on the GPU (`engram_ids.rowsMany` after the state's history), each Engram layer's rows
/// gathered from its wrapped table (`engram_kv.gatherRows`: the host-copied rows' bf16 values) and projected by its
/// wkv (`engramWkv`, as `engramApply`), handed to the GPU behind the draft: they run where the GPU would wait for the
/// host to read the draft and build the verify, and the verify gates them instead of computing them.
fn engAheadLaunch(sc: *Scope, m: *Dsv41Model, st: *const State, a: *DraftAhead, t1: u32) !void {
    if (st.hist.items.len != a.n) return;
    const ctx = &m.engram_ids.?;
    const t = try sc.keep(mlx.mlx_array_new_data(&t1, &[_]c_int{1}, 1, .uint32));
    const drafts = @min(mlx.mlx_array_size(a.ev[0]), eng_ahead_rows - 1);
    if (drafts == 0) return;
    const toks = try sc.concat(&.{ t, try sc.slice(try sc.astype(a.ev[0], .uint32), 0, 0, drafts) }, 0);
    const R = mlx.mlx_array_size(toks);
    const ids = try dkern.engram_ids.rowsMany(sc, &m.hash.?, ctx, st.hist.items, toks, 0);
    const nc = m.hash.?.cols();
    const page = std.heap.pageSize();
    for (m.engrams, 0..) |*e, ek| {
        const g = e.gpu.?;
        const tb = &e.table;
        const geo: dkern.engram_kv.Geo = .{ .w_base = tb.w_off % page, .w_stride = tb.w_stride, .s_base = tb.s_off % page, .s_stride = tb.s_stride };
        const gw = geo.words();
        const ga = try sc.keep(mlx.mlx_array_new_data(&gw, &[_]c_int{6}, 1, .uint32));
        const mine = try sc.reshape(try sc.slice(ids, 1, ek * nc, (ek + 1) * nc), &.{ci(R * nc)});
        const rows = (try dkern.engram_kv.gatherRows(sc, .{ .hd = tb.head_dim, .tb = tb.bits }, g[0], g[1], mine, ga)) orelse return;
        hold(&a.eng[ek], try engramWkv(sc, e, try sc.reshape(rows, &.{ ci(R), -1 })));
    }
    a.eng_rows = R;
    try asyncEvalAll(a.eng[0..m.engrams.len]);
    _ = eng_ahead_launched.fetchAdd(1, .monotonic);
}
/// whether a draft can be launched ahead: the stages loaded.
pub fn draftAheadOk(m: *const Dsv41Model) bool {
    return m.dspark != null and m.n_mtp > 0 and !m.draft_shard;
}
/// whether `a` is the draft `dsparkDraft(m, _, st, t1)` would make now:
/// the same token, the same position, the same state.
pub fn draftAheadFits(m: *const Dsv41Model, st: *const State, a: *const DraftAhead, t1: u32) bool {
    return a.t1 == t1 and a.n == st.n and a.gen == m.state_gen;
}
/// `dsparkDraft`'s graph from `t1` at the state as it stands, handed to the
/// GPU (`mlx_async_eval`) and not read: the draft runs while the host does other work, `dsparkDraftCollect` reads it.
/// The same ops as `dsparkDraft`'s (`draftGraph`).
pub fn dsparkDraftLaunch(m: *Dsv41Model, gpa: std.mem.Allocator, st: *State, t1: u32) !DraftAhead {
    if (!draftAheadOk(m)) return error.DraftAheadUnsupported;
    if (st.decoder_stale) return error.Dsv41DecodeOnStaleState;
    const t0 = monoUs();
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    const g = try draftGraph(&sc, m, st, t1, false, null, null);
    var out: DraftAhead = .{ .t1 = t1, .n = st.n, .gen = m.state_gen, .want_conf = g.want_conf };
    errdefer out.deinit();
    for (&out.ev, g.ev) |*slot, x| hold(slot, x);
    const v = mlx.mlx_vector_array_new_data(&out.ev, out.ev.len);
    defer _ = mlx.mlx_vector_array_free(v);
    try mlx.check(mlx.mlx_async_eval(v));
    out.launch_ns = @intCast((monoUs() - t0) * 1000);
    return out;
}
/// a launched draft read as `dsparkDraft` reads its own (`draftRead`); the
/// draft's time (`ds_draft_ns`) its launch's and its read's.
pub fn dsparkDraftCollect(m: *Dsv41Model, gpa: std.mem.Allocator, a: *DraftAhead) !DsparkDraft {
    const t0 = monoUs();
    defer m.ds_draft_ns = a.launch_ns + @as(u64, @intCast((monoUs() - t0) * 1000));
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    try evalAll(&a.ev);
    return draftRead(&sc, m, gpa, a.t1, &a.ev, a.want_conf, false);
}
/// `keep_logits` also copies the Markov-biased rows to the host. A sharded draft names its state to the other ranks
/// by its gen: only the module's own state drafts alone.
fn draftRows(m: *Dsv41Model, gpa: std.mem.Allocator, st: *State, t1: u32, keep_logits: bool) !DsparkDraft {
    if (m.draft_shard) {
        if (m.dec_state == null or st != &m.dec_state.?) return error.Dsv41TpStateNotLive;
        var out: [1]DsparkDraft = undefined;
        try dsparkDraftBatched(m, gpa, &.{st}, &.{m.state_gen}, &.{t1}, keep_logits, &out);
        return out[0];
    }
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    const g = try draftGraph(&sc, m, st, t1, keep_logits, null, null);
    var ev = g.ev;
    try evalAll(&ev);
    return draftRead(&sc, m, gpa, t1, &ev, g.want_conf, keep_logits);
}
/// A sampled draft (`MLX_SERVE_DSV41_DRAFT_SAMPLE`): the draft and its proposal `q` (f32 [B, vocab], each row
/// softmax(biased row / T), the distribution its token was drawn from; the caller frees it).
pub const SampledDraft = struct { d: DsparkDraft, q: A };

/// `MLX_SERVE_DSV41_DRAFT_SAMPLE` (default on, read each round): a sampled request's DSpark rounds draw each draft
/// token from the draft's own distribution and accept it with min(1, p / q).
pub fn draftSampleOn() bool {
    return lev.onUnlessZero(.DRAFT_SAMPLE);
}

/// Whether a sampled request's round on `m` draws its drafts (`draftSampleOn`). A sharded draft (tensor parallel) runs
/// on every rank through `dsparkDraftBatched`, which draws none, so its rounds take the `=0` path's draft.
pub fn draftSampleServes(m: *const Dsv41Model) bool {
    return !m.draft_shard and draftSampleOn();
}

/// The draft for the block at [n, n + B) as `dsparkDraft` makes it, each position's token drawn from softmax(row / T)
/// of its Markov-biased row (`u` [B, vocab] uniforms in [0, 1), `inv_t` 1 / T) instead of its argmax.
pub fn dsparkDraftSampled(m: *Dsv41Model, gpa: std.mem.Allocator, st: *State, t1: u32, u: A, inv_t: f32) !SampledDraft {
    // A sharded draft's sums and gathers need every rank (`draftSampleServes`): this rank alone would wait on them.
    if (m.draft_shard) return error.Dsv41DraftShardSampled;
    const t0 = monoUs();
    defer m.ds_draft_ns = @intCast((monoUs() - t0) * 1000);
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    const it = try sc.keep(mlx.mlx_array_new_data(&inv_t, &[_]c_int{1}, 1, .float32));
    const g = try draftGraph(&sc, m, st, t1, true, null, .{ .u = u, .inv_t = it });
    const q = try sc.softmax(try sc.mul(g.ev[2], it), -1);
    var ev = [_]A{ g.ev[0], g.ev[1], q };
    try evalAll(&ev);
    const d = try draftRead(&sc, m, gpa, t1, &ev, g.want_conf, false);
    logOnce(&draft_sample_logged, lev.line(.DRAFT_SAMPLE) ++ ": a sampled DSpark round's drafts drawn from the draft's own distribution, kept at min(1, p / q)\n");
    return .{ .d = d, .q = sc.out(q) };
}
var draft_sample_logged = std.atomic.Value(bool).init(false);

/// `draftRows`' graph (its arrays `sc`'s): the ids, the confidences (the ids again without them) and the rows `keep_logits`
/// reads (the ids again otherwise).
const DraftGraph = struct { ev: [3]A, want_conf: bool };
/// `MLX_SERVE_DSV41_SPEC_SYNC`: a draft built before the host knows its round's outcome. `t1` (`[1]` int32) and the
/// position `n` (an int32 scalar) are the verify's GPU arrays; `window` is the host's `min(sliding_window, n)`, the same
/// for every outcome.
/// `slots` / `rows_pos` (`MLX_SERVE_DSV41_DRAFT_POS_ONCE`): the window's ring slots and the draft rows' positions, made
/// once a draft for every stage (their rings share one cap), none where each stage makes its own.
pub const GpuAt = struct { t1: A, n: A, window: usize, slots: A = none, rows_pos: A = none };
/// `MLX_SERVE_DSV41_DRAFT_POS_ONCE`'s drafts (the tests' engagement count).
pub var draft_pos_once_runs = std.atomic.Value(usize).init(0);
var draft_pos_once_logged = std.atomic.Value(bool).init(false);
fn draftGraph(sc: *Scope, m: *Dsv41Model, st: *State, t1: u32, keep_logits: bool, at: ?GpuAt, sample: ?markov.Sample) !DraftGraph {
    // The draft runs under its state's ablation (`abl.ablate`), the caller's put back at its exit.
    const ablation_was = m.ablation;
    m.ablation = st.ablation;
    defer m.ablation = ablation_was;
    const c = &m.cfg;
    const B = m.ds_block;
    const hc = c.dsv4_hc_mult;
    const d = c.hidden_size;
    const ds = &m.dspark.?;
    var ids: [16]i32 = undefined;
    for (0..B) |k| ids[k] = @intCast(if (k == 0) t1 else c.dsv4_dspark_noise_token_id);
    var uids: [16]u32 = undefined;
    for (uids[0..B], ids[0..B]) |*u, v| u.* = @intCast(v);
    // A GPU token: the rows by their ids on the GPU, as `embedIds` takes them without the pack's table.
    const emb = try abl.ablate(sc, m, if (at) |g| try m.embed.rows(sc, try sc.concat(&.{ g.t1, try sc.ints(ids[1..B], &.{ci(B - 1)}) }, 0), m.act) else try embedIds(m, sc, uids[0..B], m.act));
    var x = try sc.broadcast(try sc.expand(emb, 1), &.{ ci(B), ci(hc), ci(d) });
    var pre = try onehotPre(sc, m, B);
    var at1 = at;
    if (at1) |*g| if (lev.onUnlessZero(.DRAFT_POS_ONCE) and st.ds.len > 0) {
        const cap = st.ds[0].cap;
        const one_cap = for (st.ds) |r| {
            if (r.cap != cap) break false;
        } else true;
        if (one_cap and g.window <= cap) {
            const pos = try sc.add(try sc.sub(g.n, try sc.i(@intCast(g.window))), try sc.arange(0, g.window));
            g.slots = try sc.op2(mlx.mlx_remainder, pos, try sc.i(@intCast(cap)));
            g.rows_pos = try sc.add(try sc.arange(0, B), g.n);
            _ = draft_pos_once_runs.fetchAdd(1, .monotonic);
            logOnce(&draft_pos_once_logged, lev.line(.DRAFT_POS_ONCE) ++ ": a draft's ring slots and row positions made once for every stage\n");
        }
    };
    for (0..m.n_mtp) |si| x = try stageBlock(sc, m, &.{st}, m.n_layers + si, x, &pre, B, at1);
    const hout = try hcCollapse(sc, x, pre);
    const logits = try draftLogits(sc, m, ds, st, try sc.rms(hout, ds.norm, c.rms_norm_eps));
    const want_conf = m.ds_want_conf or std.math.isFinite(m.ds_conf_thr);
    const t1a = if (at) |g| g.t1 else try sc.ints(ids[0..1], &.{1});
    return .{ .ev = try draftChain(sc, ds, draftSetOf(ds, st), m.act, logits, hout, t1a, B, want_conf, keep_logits, sample), .want_conf = want_conf };
}

/// A draft's Markov chain from the head's f32 logits [B, scored ids] and the last stage's collapse `hout` [B, dim], `t1`
/// (int32 [1]) the token before position 0, `act` the activation dtype: `DraftGraph.ev` (the drafted ids, the confidence
/// logits, the rows with `keep_logits`). A draft vocabulary `sub` (`draftSetOf`) runs the chain on its tokens: `t1`
/// taken into them, the drafts out of them. `sample` (`MLX_SERVE_DSV41_DRAFT_SAMPLE`) draws each token from softmax(row /
/// T) of its row instead of its argmax; over a vocabulary, its rows over its ids alone (with the first `k` columns of
/// the uniforms, independent as any are), so the draw's q is the vocabulary's renormalized softmax, 0 at every other
/// id, which is what the rows `keep_logits` widens (-inf past the vocabulary) give the caller's q.
pub fn draftChain(sc: *Scope, ds: *const DsparkW, sub: ?DraftSet, act: mlx.mlx_dtype, logits: A, hout: A, t1: A, B: usize, want_conf: bool, keep_logits: bool, sample: ?markov.Sample) ![3]A {
    const mk: struct { emb: A, mh: A } = if (sub) |v| .{ .emb = v.emb, .mh = v.mh } else .{ .emb = ds.markov_embed, .mh = ds.markov_head };
    var cur = if (sub) |dv| try sc.take(dv.to_draft, t1, 0) else t1;
    const draw: ?markov.Sample = if (sample) |sm| (if (sub) |dv| .{ .u = try rowMajor(sc, try sc.slice(sm.u, 1, 0, dv.k)), .inv_t = sm.inv_t } else sm) else null;
    // The fused chain (`markov.chain`: the op chain's bytes in B + 1 launches), null for a draft it does not take (the op
    // chain below).
    const fused: ?markov.Out = try markov.chain(sc.s, .{ .logits = logits, .hout = hout, .t1 = cur, .emb = mk.emb, .mh = mk.mh, .cw = ds.conf, .want_conf = want_conf, .keep = keep_logits, .sample = draw });
    if (fused) |f| {
        _ = try sc.keep(f.toks);
        if (f.conf) |fc| _ = try sc.keep(fc);
        if (f.rows) |fr| _ = try sc.keep(fr);
    }
    const ops = fused == null;
    var toks: [16]A = undefined;
    var confs: [16]A = undefined;
    var rows_k: [16]A = undefined;
    if (ops) for (0..B) |k| {
        const e = try sc.take(mk.emb, cur, 0); // [1, rank]
        const me = try sc.astype(e, .float32);
        const bias = try sc.astype(try sc.matmul(try sc.astype(e, act), try sc.t2(mk.mh)), .float32);
        const row = try sc.add(try sc.slice(logits, 0, k, k + 1), bias);
        rows_k[k] = row;
        if (want_conf) confs[k] = try sc.matmul(try sc.concat(&.{ try sc.astype(try sc.slice(hout, 0, k, k + 1), .float32), me }, -1), try sc.t2(ds.conf));
        // Sampled: Gumbel-max over row / T with position k's uniforms, as the fused step kernel draws.
        const drawn = if (draw) |sm| try sc.sub(try sc.mul(row, sm.inv_t), try sc.op1(mlx.mlx_log, try sc.op1(mlx.mlx_negative, try sc.op1(mlx.mlx_log, try sc.slice(sm.u, 0, k, k + 1))))) else row;
        cur = try sc.astype(try sc.argmax(drawn, -1), .int32);
        toks[k] = cur;
    };
    const all = if (ops) try sc.concat(toks[0..B], 0) else fused.?.toks;
    // The confidence head where the fused chain leaves it to MLX's ops (`markov.Out.conf` null): the op chain's ops on
    // the token before each position.
    const conf_ops = want_conf and (ops or fused.?.conf == null);
    if (conf_ops and !ops) for (0..B) |k| {
        const me = try sc.astype(try sc.take(mk.emb, if (k == 0) cur else try sc.slice(all, 0, k - 1, k), 0), .float32);
        confs[k] = try sc.matmul(try sc.concat(&.{ try sc.astype(try sc.slice(hout, 0, k, k + 1), .float32), me }, -1), try sc.t2(ds.conf));
    };
    const rows_all = if (!keep_logits) all else try draftRowsWhole(sc, sub, if (ops) try sc.concat(rows_k[0..B], 0) else fused.?.rows.?);
    const out_ids = if (sub) |dv| try sc.take(dv.ids, all, 0) else all;
    return .{ out_ids, if (!want_conf) out_ids else if (conf_ops) try sc.concat(confs[0..B], 0) else fused.?.conf.?, if (keep_logits) rows_all else out_ids };
}

var draft_vocab_logged = std.atomic.Value(bool).init(false);

/// A draft's Markov-biased rows `rows` [.., k] over a vocabulary `sub` as rows over every id (-inf at an id outside
/// it: the drafts never propose one); as they are without one.
fn draftRowsWhole(sc: *Scope, sub: ?DraftSet, rows: A) !A {
    const dv = sub orelse return rows;
    const sh = mlx.getShape(rows);
    var lead: [4]c_int = undefined;
    @memcpy(lead[0 .. sh.len - 1], sh[0 .. sh.len - 1]);
    lead[sh.len - 1] = 1;
    const ninf = try sc.broadcast(try sc.f(-std.math.inf(f32)), lead[0..sh.len]);
    const padded = try sc.concat(&.{ rows, try sc.astype(ninf, mlx.mlx_array_dtype(rows)) }, @intCast(sh.len - 1));
    const at = try sc.op2(mlx.mlx_minimum, dv.to_draft, try sc.i(@intCast(dv.k)));
    // A gather on the last axis can come back in another layout: the host reads the rows in row order.
    return rowMajor(sc, try sc.take(padded, at, @intCast(sh.len - 1)));
}

/// `x` row-contiguous (a copy only where it is not).
fn rowMajor(sc: *Scope, x: A) !A {
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_contiguous(&o, x, false, sc.s), &o);
}
/// `draftRows`' read of its evaluated outputs `ev` (`draftGraph`'s): the ids after `t1`, the confidences and the block's
/// length by the threshold, and the rows with `keep_logits`.
fn draftRead(sc: *Scope, m: *const Dsv41Model, gpa: std.mem.Allocator, t1: u32, ev: []const A, want_conf: bool, keep_logits: bool) !DsparkDraft {
    const B = m.ds_block;
    const all = ev[0];
    const rows_all = ev[2];
    const out_ids = try gpa.alloc(u32, B + 1);
    errdefer gpa.free(out_ids);
    out_ids[0] = t1;
    const data = mlx.mlx_array_data_int32(all) orelse return error.NoData;
    for (0..B) |k| out_ids[k + 1] = @intCast(data[k]);
    const conf = try gpa.alloc(f32, B);
    errdefer gpa.free(conf);
    var len = B;
    if (want_conf) {
        @memcpy(conf, (mlx.mlx_array_data_float32(try sc.astype(ev[1], .float32)) orelse return error.NoData)[0..B]);
        for (conf, 0..) |v, k| {
            if (v < m.ds_conf_thr) {
                len = k;
                break;
            }
        }
    } else @memset(conf, 0);
    const host_logits = try gpa.alloc(f32, if (keep_logits) B * m.vocab else 0);
    if (keep_logits) @memcpy(host_logits, (mlx.mlx_array_data_float32(rows_all) orelse return error.NoData)[0 .. B * m.vocab]);
    return .{ .ids = out_ids, .len = len, .logits = host_logits, .confidence = conf };
}

/// `dsparkDraft` of each of `states` (known to the other tensor ranks as `gens`) from its committed token `t1s[k]`,
/// into `out[k]` (each owned by the caller): the stages run once over every state's block, attention per state against
/// its own window of committed main rows, and the Markov chain steps every state's row at once. `keep_logits` also
/// copies the Markov-biased rows to the host (a sharded draft has no whole row to copy).
pub fn dsparkDraftBatched(m: *Dsv41Model, gpa: std.mem.Allocator, states: []const *State, gens: []const u64, t1s: []const u32, keep_logits: bool, out: []DsparkDraft) !void {
    if (states.len == 0 or gens.len != states.len or t1s.len != states.len) return error.Dsv41BatchUnsupported;
    if (m.draft_shard and states.len > region_rows) return error.Dsv41BatchUnsupported;
    if (m.draft_shard and keep_logits) return error.Dsv41DraftShardLogits;
    for (states) |st| if (st.decoder_stale) return error.Dsv41DecodeOnStaleState;
    if (agreed(states)) return draftBatchedUnder(m, gpa, states, gens, t1s, keep_logits, out, states[0].ablation);
    // States under different ablations draft one at a time, each under its own.
    var made: usize = 0;
    errdefer for (out[0..made]) |*o| o.deinit(gpa);
    for (0..states.len) |k| {
        try draftBatchedUnder(m, gpa, states[k..][0..1], gens[k..][0..1], t1s[k..][0..1], keep_logits, out[k..][0..1], states[k].ablation);
        made += 1;
    }
}

/// `dsparkDraftBatched` of states that ablate alike, under their `ablation`.
fn draftBatchedUnder(m: *Dsv41Model, gpa: std.mem.Allocator, states: []const *State, gens: []const u64, t1s: []const u32, keep_logits: bool, out: []DsparkDraft, ablation: ?abl.Ablation) !void {
    const ablation_was = m.ablation;
    m.ablation = ablation;
    defer m.ablation = ablation_was;
    if (m.draft_shard) try tpDraft(m, states, gens, t1s);
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    const g = try batchGraph(&sc, m, gpa, states, t1s, keep_logits);
    var ev = [_]A{ g.ids, g.conf, g.logits };
    try evalAll(&ev);
    try readDrafts(m, gpa, g, t1s, keep_logits, out);
}

/// Rank 0 of a sharded draft: the states it drafts and their first tokens to every other rank, before its first sum.
fn tpDraft(m: *const Dsv41Model, states: []const *State, gens: []const u64, t1s: []const u32) !void {
    if (m.tp.?.rank != 0) return;
    const send = clusterHooks().tp_draft orelse return error.DsvTpNotJoined;
    var p0s: [region_rows]usize = undefined;
    for (states, p0s[0..states.len]) |st, *p| p.* = st.n;
    try send(gens, p0s[0..states.len], t1s);
}

/// Tensor-parallel rank past 0: rank 0's sharded draft over its states `gens`, each first brought to `p0s[k]` as rank
/// 0 kept its open verify; the draft's sums and gathers meet rank 0's and its drafts are dropped.
pub fn tpWorkerDraft(m: *Dsv41Model, gpa: std.mem.Allocator, parked: *Parked, gens: []const u64, p0s: []const usize, t1s: []const u32) !void {
    if (!m.draft_shard or gens.len == 0 or gens.len > region_rows) return error.DistPeerDiverged;
    var states: [region_rows]*State = undefined;
    for (gens, p0s, states[0..gens.len]) |g, p0, *o| {
        const st = try tpStateOf(m, parked, g);
        try followVerifyOf(m, st, p0);
        if (st.n != p0) return error.DistPeerDiverged;
        o.* = st;
    }
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    const g = try batchGraph(&sc, m, gpa, states[0..gens.len], t1s, false);
    try evalAll(&.{g.ids});
}

/// The draft's lazy outputs: `ids` and `conf` `[N, B]`, `logits` `[N, B, vocab]`; each is `ids` where it was not asked for.
pub const BatchGraph = struct { ids: A, conf: A, logits: A };

fn wantsConfidence(m: *const Dsv41Model) bool {
    return m.ds_want_conf or std.math.isFinite(m.ds_conf_thr);
}

pub fn batchGraph(sc: *Scope, m: *Dsv41Model, gpa: std.mem.Allocator, states: []const *State, t1s: []const u32, keep_logits: bool) !BatchGraph {
    const c = &m.cfg;
    const B = m.ds_block;
    const N = states.len;
    const ids = try gpa.alloc(i32, N * B);
    defer gpa.free(ids);
    for (t1s, 0..) |t1, k| for (0..B) |j| {
        ids[k * B + j] = @intCast(if (j == 0) t1 else c.dsv4_dspark_noise_token_id);
    };
    const uids = try gpa.alloc(u32, N * B);
    defer gpa.free(uids);
    for (uids, ids) |*u, v| u.* = @intCast(v);
    const emb = try abl.ablate(sc, m, try embedIds(m, sc, uids, m.act));
    var x = try sc.broadcast(try sc.expand(emb, 1), &.{ ci(N * B), ci(c.dsv4_hc_mult), ci(c.hidden_size) });
    var pre = try onehotPre(sc, m, N * B);
    for (0..m.n_mtp) |si| x = try stageBlock(sc, m, states, m.n_layers + si, x, &pre, B, null);
    const firsts = try gpa.alloc(i32, N);
    defer gpa.free(firsts);
    for (firsts, t1s) |*f, t| f.* = @intCast(t);
    // A batch holding a sampled request's state drafts every id for every state (`draftTailOf`).
    var whole = false;
    for (states) |s| whole = whole or s.draft_whole;
    return draftTailOf(sc, m, x, pre, try sc.ints(firsts, &.{ci(N)}), wantsConfidence(m), keep_logits, whole);
}

fn readDrafts(m: *const Dsv41Model, gpa: std.mem.Allocator, g: BatchGraph, t1s: []const u32, keep_logits: bool, out: []DsparkDraft) !void {
    const B = m.ds_block;
    const N = t1s.len;
    const want_conf = wantsConfidence(m);
    const data = mlx.mlx_array_data_int32(g.ids) orelse return error.NoData;
    const conf_data: []const f32 = if (want_conf) (mlx.mlx_array_data_float32(g.conf) orelse return error.NoData)[0 .. N * B] else &.{};
    const logit_data: []const f32 = if (keep_logits) (mlx.mlx_array_data_float32(g.logits) orelse return error.NoData)[0 .. N * B * m.vocab] else &.{};
    var made: usize = 0;
    errdefer for (out[0..made]) |*o| o.deinit(gpa);
    for (out[0..N], t1s, 0..) |*o, t1, k| {
        const out_ids = try gpa.alloc(u32, B + 1);
        errdefer gpa.free(out_ids);
        out_ids[0] = t1;
        for (0..B) |j| out_ids[j + 1] = @intCast(data[k * B + j]);
        const conf = try gpa.alloc(f32, B);
        errdefer gpa.free(conf);
        var len = B;
        if (want_conf) {
            @memcpy(conf, conf_data[k * B ..][0..B]);
            for (conf, 0..) |v, j| {
                if (v < m.ds_conf_thr) {
                    len = j;
                    break;
                }
            }
        } else @memset(conf, 0);
        const host_logits = try gpa.alloc(f32, if (keep_logits) B * m.vocab else 0);
        if (keep_logits) @memcpy(host_logits, logit_data[k * B * m.vocab ..][0 .. B * m.vocab]);
        o.* = .{ .ids = out_ids, .len = len, .logits = host_logits, .confidence = conf };
        made += 1;
    }
}

/// The last stage's collapse through the head over its norm, then the Markov bigram bias chained position by position
/// (greedy), and the confidence head's logit per position when asked. A sharded draft projects this rank's rows of
/// the head and the Markov head, and each step's token is the best of every rank's (`vocabArgmax`).
pub fn draftTail(sc: *Scope, m: *const Dsv41Model, x: A, pre: A, firsts: A, want_conf: bool, keep_logits: bool) !BatchGraph {
    return draftTailOf(sc, m, x, pre, firsts, want_conf, keep_logits, false);
}

/// `draftTail`; `whole`: a state of the batch drafts every id (a sampled request's), so no state drafts on a draft
/// vocabulary. A draft vocabulary runs the chain on its tokens, as `draftGraph`'s (the file's ids: a request's prompt
/// ids are a solo draft's); a sharded draft has none (`draftHeadFor`).
fn draftTailOf(sc: *Scope, m: *const Dsv41Model, x: A, pre: A, firsts: A, want_conf: bool, keep_logits: bool, whole: bool) !BatchGraph {
    const ds = &m.dspark.?;
    const B = m.ds_block;
    const N = dim(x, 0) / B;
    const d = m.cfg.hidden_size;
    const flat = try hcCollapse(sc, x, pre);
    const hout = try sc.reshape(flat, &.{ ci(N), ci(B), ci(d) });
    const vocab_head = if (ds.draft) |*dh| dh.k > 0 else false;
    const head = if (m.draft_shard) &m.head_part.?.lin else if (whole and vocab_head) &m.head else ds.headFor(m);
    const logits = try sc.reshape(try sc.astype(try head.apply(sc, try sc.rms(flat, ds.norm, m.cfg.rms_norm_eps)), .float32), &.{ ci(N), ci(B), -1 });
    const sub = if (whole) null else draftSetOf(ds, null);
    const mk: struct { emb: A, mh: A } = if (sub) |v| .{ .emb = v.emb, .mh = v.mh } else .{ .emb = ds.markov_embed, .mh = ds.markov_head };
    var toks: [16]A = undefined;
    var confs: [16]A = undefined;
    var rows_k: [16]A = undefined;
    var cur = if (sub) |dv| try sc.take(dv.to_draft, firsts, 0) else firsts;
    for (0..B) |k| {
        const step = try markovStep(sc, m, mk.emb, mk.mh, logits, hout, cur, k, want_conf);
        rows_k[k] = step.row;
        confs[k] = step.conf;
        cur = step.tok;
        toks[k] = cur;
    }
    const all = if (sub) |dv| try rowMajor(sc, try sc.take(dv.ids, try sc.stack(toks[0..B], 1), 0)) else try sc.stack(toks[0..B], 1); // [N, B]
    return .{
        .ids = all,
        .conf = if (want_conf) try sc.astype(try sc.concat(confs[0..B], -1), .float32) else all,
        .logits = if (keep_logits) try draftRowsWhole(sc, sub, try sc.stack(rows_k[0..B], 1)) else all,
    };
}

const MarkovStep = struct { row: A, conf: A, tok: A };

/// Position `k`'s logits `[N, rows]` biased by the Markov table row (`emb`, the bigram embedding; `mh`, its head: the
/// whole tables or a draft vocabulary's) of the previous token `cur`, its greedy token and, when asked, the confidence
/// head's logit over the position's hidden row beside that embedding.
fn markovStep(sc: *Scope, m: *const Dsv41Model, emb: A, mh: A, logits: A, hout: A, cur: A, k: usize, want_conf: bool) !MarkovStep {
    const ds = &m.dspark.?;
    const N = dim(logits, 0);
    const e = try sc.take(emb, cur, 0); // [N, rank]
    const bias = try sc.astype(try sc.matmul(try sc.astype(e, m.act), try sc.t2(mh)), .float32);
    const row = try sc.add(try sc.reshape(try sc.slice(logits, 1, k, k + 1), &.{ ci(N), -1 }), bias);
    const tok = try vocabArgmax(sc, m, row);
    if (!want_conf) return .{ .row = row, .conf = row, .tok = tok };
    const hidden = try sc.astype(try sc.reshape(try sc.slice(hout, 1, k, k + 1), &.{ ci(N), ci(dim(hout, 2)) }), .float32);
    const conf = try sc.matmul(try sc.concat(&.{ hidden, try sc.astype(e, .float32) }, -1), try sc.t2(ds.conf));
    return .{ .row = row, .conf = conf, .tok = tok };
}

/// The vocabulary id of each row's largest logit `[N]` int32, the first of equal ones. A sharded draft's row holds this
/// rank's ids `[lo, hi)`: every rank's best value and id are gathered, and the first rank holding the largest wins,
/// which is the whole row's first.
pub fn vocabArgmax(sc: *Scope, m: *const Dsv41Model, row: A) !A {
    if (!m.draft_shard) return sc.astype(try sc.argmax(row, -1), .int32);
    const p = &m.head_part.?;
    const gather = clusterHooks().tp_gather orelse return error.DsvTpNotJoined;
    const N = dim(row, 0);
    const id = try sc.add(try sc.astype(try sc.argmax(row, -1), .float32), try sc.f(@floatFromInt(p.lo)));
    const mine = try sc.stack(&.{ try sc.max(row, -1, false), id }, 1); // [N, 2]: ids below 2^24 stay exact in f32
    const all = try sc.reshape(try sc.keep(try gather(mine)), &.{ ci(p.size), ci(N), 2 });
    const best = try sc.expand(try sc.argmax(try sc.reshape(try sc.slice(all, 2, 0, 1), &.{ ci(p.size), ci(N) }), 0), 0);
    const ids = try sc.takeAlong(try sc.reshape(try sc.slice(all, 2, 1, 2), &.{ ci(p.size), ci(N) }), best, 0);
    return sc.astype(try sc.reshape(ids, &.{ci(N)}), .int32);
}

/// A DSpark stage over `B` draft rows a state: the mixes, norms and FFN over every row, each state's attention
/// against its own window of committed main rows. A sharded draft sums the attention's and the MoE's output, and so
/// takes neither fused stage path (`DRAFT_FUSED`), which sum nothing.
pub fn stageBlock(sc: *Scope, m: *Dsv41Model, states: []const *State, li: usize, x: A, pre: *A, B: usize, at: ?GpuAt) !A {
    const ly = &m.layers[li];
    const si = li - m.n_layers;
    const fused = !m.draft_shard and lev.onUnlessZero(.DRAFT_FUSED);
    if (fused and states.len == 1) if (try stageFused(sc, m, states[0], li, x, pre, at)) |y| {
        logOnce(&draft_fused_logged, lev.line(.DRAFT_FUSED) ++ ": a DSpark stage on in_proj, wq_b, ffn_in and the fused MoE\n");
        return y;
    };
    const pa = try hcPreNorm(sc, m, x, pre.*, &ly.hc_attn, ly.attn_norm);
    // The projections read their weights once for every state's rows; the rope and the attention are each state's.
    const rows = try qkvRows(sc, m, ly, pa.h);
    const heads = try m.gpa.alloc(A, states.len);
    defer m.gpa.free(heads);
    for (states, heads, 0..) |st, *o, k| {
        const mine: Proj = if (states.len == 1) rows else .{ .q = try sc.slice(rows.q, 0, k * B, (k + 1) * B), .kv = try sc.slice(rows.kv, 0, k * B, (k + 1) * B), .qr = rows.qr };
        if (at) |g| {
            o.* = try dsparkHeads(sc, m, ly, mine, if (g.slots.ctx != null) try sc.take(st.ds[si].buf, g.slots, 0) else try st.ds[si].readAt(sc, g.n, g.window), g.n);
            continue;
        }
        const window = @min(m.cfg.sliding_window, st.n);
        const keys = try st.ds[si].read(sc, st.n - window, st.n);
        o.* = try dsparkHeads(sc, m, ly, mine, keys, try sc.i(ci(st.n)));
    }
    const r = if (states.len == 1) heads[0] else try sc.concat(heads, 0);
    // Not under an ablation: the fused FFN takes the attention output before `abl.ablate` could.
    if (fused and m.ablation == null) if (try stageFfnFused(sc, m, ly, r, x, &pa.sp)) |f| {
        logOnce(&draft_ffn_logged, lev.line(.DRAFT_FUSED) ++ ": a batched DSpark stage's FFN on ffn_in and the fused MoE\n");
        pre.* = f.pre;
        return f.x;
    };
    const ao = try attnOutRoped(sc, m, ly, r);
    const h = try abl.ablate(sc, m, if (m.draft_shard) try tpSum(sc, m, ao) else ao);
    const pf = try hcExpandPreNorm(sc, m, x, h, &pa.sp, pa.sp.pre, &ly.hc_ffn, ly.ffn_norm);
    const y = try abl.ablate(sc, m, try moe(sc, m, li, pf.h, none));
    pre.* = pf.sp.pre;
    return hcExpand(sc, pf.x1, y, &pf.sp);
}

/// One line the first time a default-off switch's path runs (a unit's copy each: `-Dunits` may print it once a unit).
var draft_fused_logged = std.atomic.Value(bool).init(false);
var ffn_sink_logged = std.atomic.Value(bool).init(false);
var draft_ffn_logged = std.atomic.Value(bool).init(false);
fn logOnce(flag: *std.atomic.Value(bool), comptime msg: []const u8) void {
    if (!flag.swap(true, .monotonic)) log.info(msg, .{});
}

/// One state's stage on the fused decode kernels a trunk layer's decode runs (`blockFused`): in_proj (the hc mixes, the
/// norm, q_kv), wq_b (q_norm, wq_b, the rope, the window row and the hc split) at the draft rows' positions, the stage's
/// attention, then `stageFfnFused`; null (nothing moved) where a kernel declines the stage.
fn stageFused(sc: *Scope, m: *Dsv41Model, st: *State, li: usize, x: A, pre: *A, at: ?GpuAt) !?A {
    const kp = &(m.dec.in_proj orelse return null);
    const kq = m.dec.wq_b orelse return null;
    const ly = &m.layers[li];
    const L = dim(x, 0);
    const a = try dkern.in_proj.run(sc, kp, m, ly, x, pre.*) orelse return null;
    // `GpuAt`: the rows' positions from the GPU's (the same values `rowsAt` lays out).
    const rows_pos = if (at) |g| (if (g.rows_pos.ctx != null and L == dim(g.rows_pos, 0)) g.rows_pos else try sc.add(try sc.arange(0, L), g.n)) else try dkern.wq_b.rowsAt(sc, st.n, L);
    const w = try dkern.wq_b.run(sc, m, kq, ly, li, a.qa, a.kv, a.z, rows_pos) orelse return null;
    const si = li - m.n_layers;
    const keys = if (at) |g| (if (g.slots.ctx != null) try sc.take(st.ds[si].buf, g.slots, 0) else try st.ds[si].readAt(sc, g.n, g.window)) else blk: {
        const window = @min(m.cfg.sliding_window, st.n);
        break :blk try st.ds[si].read(sc, st.n - window, st.n);
    };
    const f = try stageFfnFused(sc, m, ly, try dsparkHeadsAt(sc, m, ly, w.q, w.kv_row, keys, if (at) |g| g.n else try sc.i(ci(st.n))), x, &w.sa) orelse return null;
    pre.* = f.pre;
    _ = stage_fused_runs.fetchAdd(1, .monotonic);
    return f.x;
}

/// Stages `stageFused` served whole (in_proj and wq_b on the fused decode kernels), for the tests.
pub var stage_fused_runs = std.atomic.Value(usize).init(0);

/// A stage's attn_out and FFN over its draft rows `r` (`[L, H, hd]`, inverse-roped) on the fused decode kernels, as
/// `blockTail` runs a trunk layer's: the grouped wo_a, then `ffn_in` (wo_b, the hc expand, the FFN norm and router) and
/// the fused MoE with the hc expand. The new stream and the FFN's mix; null (nothing moved) where `ffn_in` declines.
pub fn stageFfnFused(sc: *Scope, m: *Dsv41Model, ly: *const Layer, r: A, x: A, sa: *const Split) !?struct { x: A, pre: A } {
    const L = dim(r, 0);
    if (L > dkern.max_rows or ly.wo_a.ext != null or m.dec.ffn_in == null) return null;
    const oa = try attnOutA(sc, m, ly, try sc.transpose(try sc.reshape(r, &.{ ci(L), ci(dim(ly.wo_a.w, 0)), -1 }), &.{ 1, 0, 2 }), null);
    const f = try ffnInFused(sc, m, ly, oa, x, sa) orelse return null;
    // As `blockTail`: `ffnInFused`'s routes come without the layer's down scale, which the fused fp4 launches take inside
    // under `fuse.down_scale`, else `routeScaled` puts on them (a bank without ModelOpt's per-expert scales: neither).
    if (m.fuse.down_scale) if (try fusion.ffnDownScaled(sc, m, ly, f.h2, f.idx, f.wts, f.x1, &f.sf)) |y| return .{ .x = y, .pre = f.sf.pre };
    const wts = try routeScaled(sc, ly, f.idx, f.wts);
    const y = try ffnDecode(sc, m, ly, f.h2, f.idx, wts, f.x1, &f.sf) orelse try hcExpand(sc, f.x1, try withShared(sc, m, ly, f.h2, try routed(sc, m, ly, f.h2, f.idx, wts)), &f.sf);
    return .{ .x = y, .pre = f.sf.pre };
}

pub const DsparkPending = struct {
    vl_g: A,
    b: usize,
    verify: [16]u32,
    phases: DsparkPhases = .{},
    /// When the verify was handed to the GPU (`DsparkProfile`).
    verify_at: i64 = 0,

    pub fn lapVerify(_: *DsparkPending, _: *const Dsv41Model) void {}

    pub fn deinit(self: *DsparkPending) void {
        _ = mlx.mlx_array_free(self.vl_g);
    }
};

pub fn dsparkBegin(m: *Dsv41Model, gpa: std.mem.Allocator, st: *State, t1: u32) !DsparkPending {
    var d = try dsparkDraft(m, gpa, st, t1);
    defer d.deinit(gpa);
    var p = try dsparkBeginWith(m, gpa, st, t1, &d);
    p.phases.draft_ns = m.ds_draft_ns;
    return p;
}

/// Most drafts one verify chunk carries: its rows and `t1` fit the windows' slack.
pub const VERIFY_MAX_DRAFTS: usize = RING_SLACK - 1;

/// Drafts one verify of `m` takes: on a streamed bank the verify stays a decode-phase call (`Routed.decode_ids`).
pub fn maxVerifyDrafts(m: *const Dsv41Model) usize {
    const d = verifyDraftsFor(if (m.streamed) |src| src.decode_ids else null, m.cfg.num_experts_per_tok);
    return verifyCap(d, decodeWidthVerify(m));
}

/// Whether `m`'s verifies keep to the decode-width kernels' rows, as a plain step's bits need: exact on a resident
/// bank, where a copy round's wider verify would run the prompt kernels.
fn decodeWidthVerify(m: *const Dsv41Model) bool {
    return m.exact.on and m.streamed == null;
}

/// `drafts` cut to what a verify of `dkern.max_rows` rows (drafts and `t1`) carries, where `decode_width`.
fn verifyCap(drafts: usize, decode_width: bool) usize {
    return if (decode_width) @min(drafts, dkern.max_rows - 1) else drafts;
}

test "dsv41 verify drafts: a decode-width verify, a copy round's too, stays within the decode-width rows" {
    try testing.expectEqual(dkern.max_rows - 1, verifyCap(VERIFY_MAX_DRAFTS, true));
    try testing.expectEqual(@as(usize, 3), verifyCap(3, true));
    try testing.expectEqual(VERIFY_MAX_DRAFTS, verifyCap(VERIFY_MAX_DRAFTS, false));
}

/// The draft a copy round must outrun to be worth a round (`dsparkCopyLen`): the stage block, whose drafts a stage round
/// verifies anyway. A decode-width verify (`decodeWidthVerify`) carries at most `maxVerifyDrafts` drafts, the block's
/// own width, so there a copy of that many is worth its round (no stage forward, an agreement long enough to be strong).
pub fn copyBlock(m: *const Dsv41Model) usize {
    return if (decodeWidthVerify(m)) @min(m.ds_block, maxVerifyDrafts(m) -| 1) else m.ds_block;
}

fn verifyDraftsFor(decode_ids: ?usize, top_k: usize) usize {
    const ids = decode_ids orelse return VERIFY_MAX_DRAFTS;
    return @min(VERIFY_MAX_DRAFTS, ids / top_k -| 1);
}

test "dsv41 streamed phase: a call wider than a decode-phase call's routed ids runs the prompt phase" {
    // The EXL3 bank: 48 ids a decode call, top-6. A 12-token prompt fit the decode regions and failed `NotPrefill`.
    try testing.expect(!promptPhase(8, 6, 48));
    try testing.expect(promptPhase(9, 6, 48));
    try testing.expect(promptPhase(12, 6, 48));
    try testing.expect(promptPhase(region_rows + 1, 1, 4096));
    try testing.expect(!promptPhase(region_rows, 1, 4096));
}

test "dsv41 verify drafts: a streamed bank's verify (drafts + the committed token, top-k ids each) stays on its decode lane" {
    try std.testing.expectEqual(VERIFY_MAX_DRAFTS, verifyDraftsFor(null, 6));
    const d = verifyDraftsFor(48, 6);
    try std.testing.expectEqual(@as(usize, 7), d);
    try std.testing.expect((d + 1) * 6 <= 48);
}

/// Arm the rollback anchors and append `[t1, drafts…]` as a verify chunk;
/// the returned `vl_g` holds every position's logits, lazily. The drafts
/// may be the stages' block or a copied continuation (`VERIFY_MAX_DRAFTS`).
pub fn dsparkBeginWith(m: *Dsv41Model, gpa: std.mem.Allocator, st: *State, t1: u32, d: *const DsparkDraft) !DsparkPending {
    const b = d.len;
    if (b > VERIFY_MAX_DRAFTS) return error.TooManyDrafts;
    if (st.decoder_stale) return error.Dsv41DecodeOnStaleState;
    try armVerify(st, m.n_layers);
    var ids: [16]u32 = undefined;
    ids[0] = t1;
    @memcpy(ids[1 .. b + 1], d.ids[1 .. b + 1]);
    const t0 = monoUs();
    // `MLX_SERVE_DSV41_SPEC_ENGRAM_AHEAD`: the kv made ahead serves this verify's graph only.
    defer m.dropEngNext();
    const vl = extend(m, gpa, st, ids[0 .. b + 1], .all) catch |e| {
        st.dropVerify();
        return e;
    };
    return .{ .vl_g = vl, .b = b, .verify = ids, .verify_at = t0 };
}

/// The rollback anchors a verify chunk restores to.
pub fn armVerify(st: *State, nl: usize) !void {
    var v: Verify = .{
        .n0 = st.n,
        .comp_used = try st.gpa.alloc(usize, nl),
        .idx_used = try st.gpa.alloc(usize, nl),
        .pend_kv = try st.gpa.alloc(A, nl),
        .pend_gate = try st.gpa.alloc(A, nl),
    };
    for (st.layers, 0..) |*ls, li| {
        v.comp_used[li] = if (ls.comp) |r| r.used else 0;
        v.idx_used[li] = if (ls.idx_k) |r| r.used else 0;
        v.pend_kv[li] = none;
        v.pend_gate[li] = none;
    }
    st.verify = v;
}

/// Back to `keep_n` positions past the verify chunk's start: offsets roll back and each pooling
/// compressor's open group is re-cut from the chunk's rows.
fn rollbackVerify(m: *Dsv41Model, st: *State, keep_n: usize) !void {
    var sc = Scope.init(st.gpa, m.s);
    defer sc.deinit();
    const v = &st.verify.?;
    const end = v.n0 + keep_n;
    for (st.layers, 0..) |*ls, li| {
        const r = m.ratio(li);
        if (ls.comp) |*rows| rows.used = v.comp_used[li] + (end / r - v.n0 / r);
        if (ls.idx_k) |*rows| rows.used = v.idx_used[li] + (end / r - v.n0 / r);
        if (r > 1 and v.pend_kv[li].ctx != null) {
            const first = v.n0 - v.n0 % r; // position of pend_kv[li] row 0
            const lo = end - end % r - first;
            const hi = end - first;
            if (ls.pend_kv.ctx != null) _ = mlx.mlx_array_free(ls.pend_kv);
            if (ls.pend_gate.ctx != null) _ = mlx.mlx_array_free(ls.pend_gate);
            ls.pend_kv = if (hi > lo) sc.out(try sc.slice(v.pend_kv[li], 0, lo, hi)) else none;
            ls.pend_gate = if (hi > lo) sc.out(try sc.slice(v.pend_gate[li], 0, lo, hi)) else none;
        }
    }
    st.n = end;
    if (st.hist.items.len > end) st.hist.shrinkRetainingCapacity(end);
}

/// Keep `accepted + 1` of the verify chunk's positions: offsets roll back,
/// each pooling compressor's open group is re-cut from the chunk's rows, and
/// the kept positions' main rows go to the DSpark windows.
pub fn dsparkFinish(m: *Dsv41Model, gpa: std.mem.Allocator, st: *State, pending: *DsparkPending, accepted: usize, next_token: u32) !DsparkRound {
    return dsparkFinishWith(m, gpa, st, pending, accepted, next_token, false);
}

fn dsparkFinishWith(m: *Dsv41Model, gpa: std.mem.Allocator, st: *State, pending: *DsparkPending, accepted: usize, next_token: u32, committed: bool) !DsparkRound {
    const keep_n = accepted + 1;
    const t0 = monoUs();
    try finishVerifyWith(m, gpa, st, keep_n, committed);
    const t1 = monoUs();
    const tokens = try gpa.alloc(u32, keep_n);
    @memcpy(tokens, pending.verify[0..keep_n]);
    var ph = pending.phases;
    // The verify: handed over, run, and read back by the engine's acceptance.
    ph.verify_ns = @intCast(@max(t0 - pending.verify_at, 0) * 1000);
    ph.rollback_ns = @intCast((t1 - t0) * 1000);
    ph.accepted = @intCast(accepted);
    ph.committed = @intCast(keep_n);
    ph.submitted = @intCast(pending.b);
    return .{ .tokens = tokens, .next_token = next_token, .accepted = @intCast(accepted), .phases = ph };
}

/// Keep the first `keep_n` positions of `st`'s open verify chunk (`extendBatched` with `verify`, or
/// `dsparkBeginWith`): the rest rolls back and the kept positions' main rows go to the DSpark windows.
pub fn finishVerify(m: *Dsv41Model, gpa: std.mem.Allocator, st: *State, keep_n: usize) !void {
    return finishVerifyWith(m, gpa, st, keep_n, false);
}

/// `finishVerify`; `committed`: the chunk's main rows are in the DSpark windows already (`syncRound` wrote every row),
/// so only `st.mh` takes the last kept one.
fn finishVerifyWith(m: *Dsv41Model, gpa: std.mem.Allocator, st: *State, keep_n: usize, committed: bool) !void {
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    defer st.dropVerify();
    const v = &st.verify.?;
    if (v.n0 + keep_n < st.n) try rollbackVerify(m, st, keep_n);
    if (v.mh.ctx == null or keep_n == 0) return;
    if (!committed) return commitMain(&sc, m, st, try sc.slice(v.mh, 0, 0, keep_n), v.n0);
    if (st.mh.ctx != null) _ = mlx.mlx_array_free(st.mh);
    st.mh = sc.out(try sc.slice(v.mh, 0, keep_n - 1, keep_n));
}

pub fn dsparkObserve(m: *Dsv41Model, ph: DsparkPhases) void {
    if (m.ds_prof) |*p| {
        p.observe(ph);
        if (p.rounds % 16 == 0) p.report();
    }
}

/// One greedy round: draft, verify, keep the longest prefix the trunk's own
/// argmax agrees with, and the trunk's token after it.
pub fn dsparkRound(m: *Dsv41Model, gpa: std.mem.Allocator, st: *State, t1: u32, accepted_cap: usize) !DsparkRound {
    var d = try dsparkDraft(m, gpa, st, t1);
    defer d.deinit(gpa);
    return dsparkRoundWith(m, gpa, st, t1, &d, accepted_cap);
}

/// Each verify row's greedy id `[rows]` int32 (evaluated) over `vl` `[rows, V]`, as the serial sampler's argmax runs:
/// over `where(suppress, -inf, logits)` (`applySuppressMask`), so a round never commits an id plain decode masks.
fn greedyRows(vl: A, suppress: A, s: mlx.mlx_stream) !A {
    var masked = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(masked);
    if (suppress.ctx != null) {
        const neg_inf = mlx.mlx_array_new_float(-std.math.inf(f32));
        defer _ = mlx.mlx_array_free(neg_inf);
        try mlx.check(mlx.mlx_where(&masked, suppress, neg_inf, vl, s));
    }
    var am = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(am);
    try mlx.check(mlx.mlx_argmax_axis(&am, if (suppress.ctx != null) masked else vl, -1, false, s));
    var am32 = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(am32);
    try mlx.check(mlx.mlx_astype(&am32, am, .int32, s));
    try mlx.check(mlx.mlx_array_eval(am32));
    return am32;
}

test "dsv41 dspark: a greedy round's ids skip the ids the serial sampler masks" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const vl = mlx.mlx_array_new_data(&[_]f32{ 0.1, 0.9, 0.5, 0.6, 0.7, 0.3 }, &[_]c_int{ 2, 3 }, 2, .float32);
    defer _ = mlx.mlx_array_free(vl);
    const mask = mlx.mlx_array_new_data(&[_]bool{ false, true, false }, &[_]c_int{3}, 1, .bool_);
    defer _ = mlx.mlx_array_free(mask);
    const got = try greedyRows(vl, mask, s);
    defer _ = mlx.mlx_array_free(got);
    try testing.expectEqualSlices(i32, &.{ 2, 0 }, mlx.mlx_array_data_int32(got).?[0..2]);
    const raw = try greedyRows(vl, none, s);
    defer _ = mlx.mlx_array_free(raw);
    try testing.expectEqualSlices(i32, &.{ 1, 1 }, mlx.mlx_array_data_int32(raw).?[0..2]);
}

/// `dsparkRound` over a given draft (a copied continuation).
pub fn dsparkRoundWith(m: *Dsv41Model, gpa: std.mem.Allocator, st: *State, t1: u32, d: *const DsparkDraft, accepted_cap: usize) !DsparkRound {
    var pending = try dsparkBeginWith(m, gpa, st, t1, d);
    defer pending.deinit();
    if (syncServes(m, st)) {
        var r = try syncRound(m, gpa, st, &pending, d, accepted_cap);
        r.phases.draft_ns = m.ds_draft_ns;
        dsparkObserve(m, r.phases);
        return r;
    }
    const am32 = try greedyRows(pending.vl_g, if (m.exact.argmax) m.suppress else none, m.s);
    defer _ = mlx.mlx_array_free(am32);
    const best = mlx.mlx_array_data_int32(am32) orelse return error.NoData;
    var accepted: usize = 0;
    while (accepted < pending.b and @as(u32, @intCast(best[accepted])) == d.ids[accepted + 1]) accepted += 1;
    accepted = @min(accepted, accepted_cap);
    var r = try dsparkFinish(m, gpa, st, &pending, accepted, @intCast(best[accepted]));
    r.phases.draft_ns = m.ds_draft_ns;
    dsparkObserve(m, r.phases);
    return r;
}

/// `MLX_SERVE_DSV41_SPEC_SYNC` rounds taken (`syncRound`), for the tests and the engaged check.
pub var sync_rounds = std.atomic.Value(u64).init(0);
/// Queued drafts a round collected (`dsparkDraft`).
pub var sync_collects = std.atomic.Value(u64).init(0);
var sync_logged = std.atomic.Value(bool).init(false);
/// Test plant: `syncRound`'s next draft drafts from this many positions further on (0 served).
var sync_plant: i32 = 0;

/// Whether `st`'s open verify takes `syncRound`: the switch on, the stages loaded, one process (no pair, no tensor
/// split), a resident bank and embedding (the draft's rows gathered by GPU ids), and a context at least the sliding
/// window long (the draft's window rows the same count whatever the round keeps).
fn syncServes(m: *const Dsv41Model, st: *const State) bool {
    if (!lev.onUnlessZero(.SPEC_SYNC) or !draftAheadOk(m)) return false;
    if (m.pair != null or m.tp != null or m.streamed != null or m.embed_tab != null) return false;
    if (m.ds_block < 2 or m.ds_block > 16) return false;
    const v = st.verify orelse return false;
    return v.mh.ctx != null and v.n0 + 1 >= m.cfg.sliding_window;
}

/// `syncRound`'s accept on the GPU: `greedyRows`' masked argmax of every row of `vl` `[b + 1, V]`, the count `acc` of
/// leading rows whose id is the next draft's (`want`, `b` ids) capped at `cap`, the token after them `next` (`[1]`)
/// and the position `n` = `acc + n1` (int32 scalars), all lazy.
fn acceptGraph(sc: *Scope, vl_in: A, suppress: A, want: []const i32, cap: usize, n1: usize) !struct { acc: A, next: A, n: A } {
    const b = want.len;
    const vl = if (suppress.ctx != null) try sc.where(suppress, try sc.f(-std.math.inf(f32)), vl_in) else vl_in;
    const am = try sc.astype(try sc.argmax(vl, -1), .int32); // [b + 1]
    var acc = try sc.i(0);
    if (b > 0 and cap > 0) {
        const miss = try sc.op1(mlx.mlx_logical_not, try sc.op2(mlx.mlx_equal, try sc.slice(am, 0, 0, b), try sc.ints(want, &.{ci(b)})));
        const first = try sc.reduce(mlx.mlx_min_axis, try sc.where(miss, try sc.arange(0, b), try sc.i(@intCast(b))), 0, false);
        acc = try sc.op2(mlx.mlx_minimum, first, try sc.i(@intCast(cap)));
    }
    return .{ .acc = acc, .next = try sc.take(am, try sc.reshape(acc, &.{1}), 0), .n = try sc.add(acc, try sc.i(@intCast(n1))) };
}

/// Under `MLX_SERVE_DSV41_SPEC_SYNC`, at load: `syncRound`'s accept and its draft's GPU-position ops (the window read,
/// the rows' positions, the block's ids) once on small rows of the served dtypes, so the first round compiles none of
/// them (the drafting backoff would read that compile as the round's cost).
pub fn syncWarm(m: *Dsv41Model) !void {
    if (!lev.onUnlessZero(.SPEC_SYNC) or m.dspark == null) return;
    var sc = Scope.init(m.gpa, m.s);
    defer sc.deinit();
    const V = m.vocab;
    const vl = try sc.zeros(&.{ 3, ci(V) }, .float32);
    const mask = try sc.zeros(&.{ci(V)}, .bool_);
    var out: std.ArrayList(A) = .empty;
    defer out.deinit(m.gpa);
    for ([_]A{ none, mask }) |sup| {
        const ag = try acceptGraph(&sc, vl, sup, &.{ 1, 2 }, 2, m.cfg.sliding_window);
        var ring = try Ring.init(m.cfg.sliding_window + RING_SLACK, m.cfg.head_dim, m.act, m.s);
        defer ring.deinit();
        const B = @max(m.ds_block, 2);
        var noise: [16]i32 = @splat(@intCast(m.cfg.dsv4_dspark_noise_token_id));
        try out.appendSlice(m.gpa, &.{ ag.acc, ag.next, ag.n, try ring.readAt(&sc, ag.n, m.cfg.sliding_window), try sc.add(try sc.arange(0, B), ag.n), try sc.concat(&.{ ag.next, try sc.ints(noise[0 .. B - 1], &.{ci(B - 1)}) }, 0) });
        try evalAll(out.items);
        out.clearRetainingCapacity();
    }
}

/// The host ms the last round spent on the next round's draft less what an earlier round spent on this one's
/// (`ds_shift_ns`), taken: the engine's round time less it is the round's own draft and verify, as without the switch.
pub fn takeRoundShiftMs(m: *Dsv41Model) f32 {
    const ns = m.ds_shift_ns;
    m.ds_shift_ns = 0;
    return @as(f32, @floatFromInt(ns)) / std.time.ns_per_ms;
}

/// `MLX_SERVE_DSV41_SPEC_SYNC`'s greedy round over the open verify `pending`: the accept on the GPU (the masked argmax
/// of every row, the first row whose id is not the next draft's, capped), every verify row's main rows to the DSpark
/// windows at the chunk's start, and the next round's draft from the GPU's next token and position, all handed to the
/// GPU before the host reads the count. The host then rolls back what the count drops and keeps the queued draft
/// (`ds_next`) for `dsparkDraft`. The verify, the accept rule and the draft are the host round's ops; the windows'
/// rows past the kept positions are written too, ahead of every read of them (a round's window read ends at its
/// position, and the next verify writes from there).
fn syncRound(m: *Dsv41Model, gpa: std.mem.Allocator, st: *State, pending: *DsparkPending, d: *const DsparkDraft, accepted_cap: usize) !DsparkRound {
    const b = pending.b;
    const v = &st.verify.?;
    const n0 = v.n0;
    m.dropNext();
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    var want: [16]i32 = undefined;
    for (0..b) |k| want[k] = @intCast(d.ids[k + 1]);
    const ag = try acceptGraph(&sc, pending.vl_g, if (m.exact.argmax) m.suppress else none, want[0..b], @min(accepted_cap, b), n0 + 1 + @as(usize, @intCast(@max(sync_plant, 0))));
    const acc = ag.acc;
    const next = ag.next;
    const n_gpu = ag.n;
    try commitRows(&sc, m, st, v.mh, n0);
    const t_launch = monoUs();
    const g = try draftGraph(&sc, m, st, 0, false, .{ .t1 = next, .n = n_gpu, .window = m.cfg.sliding_window }, null);
    var ahead: DraftAhead = .{ .t1 = 0, .n = 0, .gen = m.state_gen, .want_conf = g.want_conf, .st = st };
    errdefer ahead.deinit();
    for (&ahead.ev, g.ev) |*slot, x| hold(slot, x);
    // the count and the token as their own buffer, the draft behind them: the host's wait ends with the accept
    try asyncEvalAll(&.{ acc, next });
    try asyncEvalAll(&ahead.ev);
    ahead.launch_ns = @intCast((monoUs() - t_launch) * 1000);
    try evalAll(&.{ acc, next });
    const accepted: usize = @intCast((mlx.mlx_array_data_int32(acc) orelse return error.NoData)[0]);
    const next_token: u32 = @intCast((mlx.mlx_array_data_int32(next) orelse return error.NoData)[0]);
    ahead.t1 = next_token;
    ahead.n = n0 + accepted + 1;
    const r = try dsparkFinishWith(m, gpa, st, pending, accepted, next_token, true);
    if (engAheadOn() and engAheadServes(m)) try engAheadLaunch(&sc, m, st, &ahead, next_token);
    m.ds_shift_ns += @intCast(ahead.launch_ns);
    m.ds_next = ahead;
    _ = sync_rounds.fetchAdd(1, .monotonic);
    if (!sync_logged.swap(true, .monotonic)) log.info(lev.line(.SPEC_SYNC) ++ ": the accept on the GPU, the next draft queued behind the verify\n", .{});
    return r;
}

// ── tests ────────────────────────────────────────────────────────────────

const testing = std.testing;

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;

/// A tiny pack from tests/dump_dsv41_fixtures.py, its reference outputs,
/// and the model in f32. MLX runs f32 GEMMs as TF32 on M5 unless told not
/// to, and reads the switch once, at the process's first matmul: a full-suite
/// run sets `MLX_ENABLE_TF32=0` itself. The reference is plain f32.
const Tiny = struct {
    cfg: Config,
    dir: []const u8,
    w: Weights,
    fx: Weights,
    m: *Dsv41Model,

    fn open(root: []const u8, pack: []const u8, fixture: []const u8) !Tiny {
        return openAct(root, pack, fixture, .float32);
    }

    fn openAct(root: []const u8, pack: []const u8, fixture: []const u8, act: mlx.mlx_dtype) !Tiny {
        _ = setenv("MLX_ENABLE_TF32", "0", 1);
        const gpa = testing.allocator;
        const io = std.Io.Threaded.global_single_threaded.io();
        const dir = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ root, pack });
        errdefer gpa.free(dir);
        const cfg = try testConfig(io, dir);
        var w = try loadPack(io, gpa, dir, false);
        errdefer w.deinit();
        var fx = try resident.loadWeightsFile(gpa, dir, fixture);
        errdefer fx.deinit();
        const m = try init(gpa, &cfg, &w, mlx.gpuStream(), .{ .act = act, .dspark = true, .pack_dir = dir });
        return .{ .cfg = cfg, .dir = dir, .w = w, .fx = fx, .m = m };
    }

    fn deinit(self: *Tiny) void {
        self.m.deinit();
        self.fx.deinit();
        self.w.deinit();
        testing.allocator.free(self.dir);
    }

    fn host(self: *const Tiny, name: []const u8) ![]f32 {
        return hostF32(self.fx.get(name) orelse return error.MissingFixture);
    }

    fn ids(self: *const Tiny) ![]u32 {
        const a = self.fx.get("ids") orelse return error.MissingFixture;
        try mlx.check(mlx.mlx_array_eval(a));
        const d = mlx.mlx_array_data_int32(a) orelse return error.NoData;
        const out = try testing.allocator.alloc(u32, mlx.mlx_array_size(a));
        for (out, 0..) |*o, k| o.* = @intCast(d[k]);
        return out;
    }
};

pub fn hostI32(a: A) ![]i32 {
    try mlx.check(mlx.mlx_array_eval(a));
    const p = mlx.mlx_array_data_int32(a) orelse return error.NoData;
    return testing.allocator.dupe(i32, p[0..mlx.mlx_array_size(a)]);
}

pub fn hostF32(a: A) ![]f32 {
    var c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c);
    try mlx.check(mlx.mlx_contiguous(&c, a, false, mlx.gpuStream()));
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_astype(&f, c, .float32, mlx.gpuStream()));
    try mlx.check(mlx.mlx_array_eval(f));
    const d = mlx.mlx_array_data_float32(f) orelse return error.NoData;
    return testing.allocator.dupe(f32, d[0..mlx.mlx_array_size(f)]);
}

/// Rows of `got` against `want` (`rows` x `width`): every row's cosine and
/// norm ratio, and the largest error against the reference's peak.
fn expectRowsClose(label: []const u8, got: []const f32, want: []const f32, width: usize) !void {
    try testing.expectEqual(want.len, got.len);
    var peak: f64 = 0;
    for (want) |v| peak = @max(peak, @abs(v));
    var worst_cos: f64 = 1;
    var worst_ratio: f64 = 1;
    var worst_err: f64 = 0;
    var argmax_miss: usize = 0;
    for (0..want.len / width) |r| {
        const g = got[r * width ..][0..width];
        const w = want[r * width ..][0..width];
        var dot: f64 = 0;
        var gg: f64 = 0;
        var ww: f64 = 0;
        var ag: usize = 0;
        var aw: usize = 0;
        for (g, w, 0..) |a, b, k| {
            dot += @as(f64, a) * b;
            gg += @as(f64, a) * a;
            ww += @as(f64, b) * b;
            worst_err = @max(worst_err, @abs(@as(f64, a) - b) / peak);
            if (a > g[ag]) ag = k;
            if (b > w[aw]) aw = k;
        }
        worst_cos = @min(worst_cos, dot / @sqrt(gg * ww));
        const ratio = @sqrt(gg / ww);
        if (@abs(ratio - 1) > @abs(worst_ratio - 1)) worst_ratio = ratio;
        if (ag != aw) argmax_miss += 1;
    }
    std.debug.print("{s}: min cos {d:.7} rms ratio {d:.6} max err {e:.2} argmax misses {d}\n", .{ label, worst_cos, worst_ratio, worst_err, argmax_miss });
    try testing.expect(worst_cos > 0.9999);
    try testing.expect(@abs(worst_ratio - 1) < 1e-3);
    try testing.expectEqual(@as(usize, 0), argmax_miss);
}

/// The confidence head's logits `got` against the reference's (`want`, blocks of `B`): the largest error within 1e-3
/// of the reference's peak; the reference one position on in each block (each logit read with the Markov embedding
/// of the wrong token) must miss by ten times that.
fn expectConfClose(label: []const u8, got: []const f32, want: []const f32, B: usize) !void {
    try testing.expectEqual(want.len, got.len);
    var peak: f64 = 0;
    for (want) |v| peak = @max(peak, @abs(v));
    var err: f64 = 0;
    var shifted: f64 = 0;
    for (got, want, 0..) |g, w, i| {
        err = @max(err, @abs(@as(f64, g) - w) / peak);
        if (i % B + 1 < B) shifted = @max(shifted, @abs(@as(f64, g) - want[i + 1]) / peak);
    }
    std.debug.print("{s}: max err {e:.2} of the peak {d:.3}; shifted one position {e:.2}\n", .{ label, err, peak, shifted });
    try testing.expect(err <= 1e-3);
    try testing.expect(shifted > 1e-2);
}

fn logitsHost(m: *Dsv41Model, st: *State, ids: []const u32, want: Want) ![]f32 {
    const l = try extend(m, testing.allocator, st, ids, want);
    defer _ = mlx.mlx_array_free(l);
    return hostF32(l);
}

test "dsv41 fixture: prefill, chunked prefill, spans and decode match DeepSeek's reference (DSV41_TINY)" {
    const root = std.mem.span(std.c.getenv("DSV41_TINY") orelse return error.SkipZigTest);
    const gpa = testing.allocator;
    for ([_][]const u8{ "pipe", "repack" }) |pack| {
        var t = try Tiny.open(root, pack, "fixture.safetensors");
        defer t.deinit();
        const ids = try t.ids();
        defer gpa.free(ids);
        const V = t.m.vocab;
        const full_ref = try t.host("logits_full");
        defer gpa.free(full_ref);
        const dec_ref = try t.host("logits_decode");
        defer gpa.free(dec_ref);
        const n_prompt = ids.len - dec_ref.len / V;
        var label: [64]u8 = undefined;

        var st = try initState(t.m, gpa);
        const full = try logitsHost(t.m, &st, ids, .all);
        st.deinit();
        defer gpa.free(full);
        try expectRowsClose(try std.fmt.bufPrint(&label, "{s} full prefill", .{pack}), full, full_ref, V);

        // Chunk boundaries inside a ratio-2 group and inside the window.
        st = try initState(t.m, gpa);
        var chunked: std.ArrayList(f32) = .empty;
        defer chunked.deinit(gpa);
        var lo: usize = 0;
        for ([_]usize{ 13, 14, 31, ids.len }) |hi| {
            const part = try logitsHost(t.m, &st, ids[lo..hi], .all);
            defer gpa.free(part);
            try chunked.appendSlice(gpa, part);
            lo = hi;
        }
        st.deinit();
        try expectRowsClose(try std.fmt.bufPrint(&label, "{s} chunked prefill", .{pack}), chunked.items, full_ref, V);

        // Several spans per layer (layer-major) give the same rows.
        t.m.span = 7;
        st = try initState(t.m, gpa);
        const spanned = try logitsHost(t.m, &st, ids, .all);
        st.deinit();
        t.m.span = SPAN;
        defer gpa.free(spanned);
        try expectRowsClose(try std.fmt.bufPrint(&label, "{s} 7-row spans", .{pack}), spanned, full_ref, V);

        // The MoE over several spans at once (9-row spans, two or all of them per call).
        t.m.span = 9;
        for ([_]usize{ 18, 4096 }) |moe_rows| {
            t.m.moe_rows = moe_rows;
            st = try initState(t.m, gpa);
            const wide = try logitsHost(t.m, &st, ids, .all);
            st.deinit();
            defer gpa.free(wide);
            try expectRowsClose(try std.fmt.bufPrint(&label, "{s} {d}-row MoE blocks", .{ pack, moe_rows }), wide, full_ref, V);
        }
        t.m.span = SPAN;
        t.m.moe_rows = MOE_ROWS;

        st = try initState(t.m, gpa);
        defer st.deinit();
        gpa.free(try logitsHost(t.m, &st, ids[0..n_prompt], .last));
        var dec: std.ArrayList(f32) = .empty;
        defer dec.deinit(gpa);
        const draft_ids = t.fx.get("draft_ids");
        const draft_ref = if (draft_ids != null) try t.host("draft_logits") else &.{};
        defer if (draft_ids != null) gpa.free(draft_ref);
        const conf_ref = if (draft_ids != null) try t.host("draft_conf") else &.{};
        defer if (draft_ids != null) gpa.free(conf_ref);
        var drafted: std.ArrayList(f32) = .empty;
        defer drafted.deinit(gpa);
        var confs: std.ArrayList(f32) = .empty;
        defer confs.deinit(gpa);
        t.m.ds_want_conf = true;
        for (n_prompt..ids.len) |i| {
            const row = try logitsHost(t.m, &st, ids[i .. i + 1], .last);
            defer gpa.free(row);
            try dec.appendSlice(gpa, row);
            if (draft_ids == null) continue;
            // The draft continues from the reference's own pick.
            const ref_row = dec_ref[(i - n_prompt) * V ..][0..V];
            var t1: u32 = 0;
            for (ref_row, 0..) |v, k| {
                if (v > ref_row[t1]) t1 = @intCast(k);
            }
            var d = try draftRows(t.m, gpa, &st, t1, true);
            defer d.deinit(gpa);
            try drafted.appendSlice(gpa, d.logits);
            try confs.appendSlice(gpa, d.confidence);
        }
        try expectRowsClose(try std.fmt.bufPrint(&label, "{s} decode", .{pack}), dec.items, dec_ref, V);
        if (draft_ids != null) {
            try expectRowsClose(try std.fmt.bufPrint(&label, "{s} DSpark draft", .{pack}), drafted.items, draft_ref, V);
            try expectConfClose(try std.fmt.bufPrint(&label, "{s} DSpark confidence", .{pack}), confs.items, conf_ref, t.m.ds_block);
        }
    }
}

test "dsv41 fixture ladder: with the QAT round-trips off every layer matches in f32 (DSV41_TINY)" {
    const root = std.mem.span(std.c.getenv("DSV41_TINY") orelse return error.SkipZigTest);
    const gpa = testing.allocator;
    for ([_][]const u8{ "pipe", "repack" }) |pack| {
        var t = try Tiny.open(root, pack, "fixture_noqat.safetensors");
        defer t.deinit();
        t.m.qat_off = true;
        const ids = try t.ids();
        defer gpa.free(ids);
        var tr: Trace = .{ .gpa = gpa };
        defer tr.deinit();
        t.m.trace = &tr;
        var st = try initState(t.m, gpa);
        defer st.deinit();
        gpa.free(try logitsHost(t.m, &st, ids, .all));
        t.m.trace = null;
        for (st.layers, 0..) |*ls, li| {
            inline for (.{ "comp", "idx_k" }, .{ "comp_{d}", "idxk_{d}" }) |field, name| {
                if (@field(ls, field)) |r| {
                    const v = try r.view(r.used, mlx.gpuStream());
                    defer _ = mlx.mlx_array_free(v);
                    try tr.put(name, .{li}, v);
                }
            }
        }
        std.debug.print("{s}:\n", .{pack});
        for (tr.items.items) |it| {
            const want = t.host(it.name) catch continue;
            defer gpa.free(want);
            const got = try hostF32(it.arr);
            defer gpa.free(got);
            if (std.mem.startsWith(u8, it.name, "topk")) {
                var diff: usize = 0;
                for (got, want) |a, b| diff += @intFromBool(a != b);
                std.debug.print("  {s:<10} {d}/{d} picks differ\n", .{ it.name, diff, got.len });
                try testing.expectEqual(@as(usize, 0), diff);
                continue;
            }
            var dot: f64 = 0;
            var gg: f64 = 0;
            var ww: f64 = 0;
            var worst: f64 = 0;
            var peak: f64 = 0;
            for (got, want) |a, b| {
                dot += @as(f64, a) * b;
                gg += @as(f64, a) * a;
                ww += @as(f64, b) * b;
                worst = @max(worst, @abs(@as(f64, a) - b));
                peak = @max(peak, @abs(b));
            }
            std.debug.print("  {s:<10} cos {d:.7} ratio {d:.5} max err {e:.2}\n", .{ it.name, dot / @sqrt(gg * ww), @sqrt(gg / ww), worst / peak });
            try testing.expect(worst / peak < 1e-4);
        }
    }
}

fn argmaxRow(row: []const f32) u32 {
    var best: usize = 0;
    for (row, 0..) |v, k| {
        if (v > row[best]) best = k;
    }
    return @intCast(best);
}

/// Greedy tokens from `st` after `prompt` (prefilled here), `n` of them.
fn serialGreedy(m: *Dsv41Model, st: *State, prompt: []const u32, n: usize, out: []u32) !u32 {
    var row = try logitsHost(m, st, prompt, .last);
    var t = argmaxRow(row);
    for (0..n) |k| {
        testing.allocator.free(row);
        out[k] = t;
        row = try logitsHost(m, st, &.{t}, .last);
        t = argmaxRow(row);
    }
    testing.allocator.free(row);
    return t;
}

test "dsv41 decode: a token still on the GPU decodes as its host id does, Engram layers included (DSV41_TINY)" {
    const root = std.mem.span(std.c.getenv("DSV41_TINY") orelse return error.SkipZigTest);
    const gpa = testing.allocator;
    var t = try Tiny.open(root, "repack", "fixture.safetensors");
    defer t.deinit();
    try testing.expect(t.m.engrams.len > 0);
    const ids = try t.ids();
    defer gpa.free(ids);
    var host_st = try initState(t.m, gpa);
    defer host_st.deinit();
    var gpu_st = try initState(t.m, gpa);
    defer gpu_st.deinit();
    var lh = try extend(t.m, gpa, &host_st, ids, .last);
    defer _ = mlx.mlx_array_free(lh);
    var lg = try extend(t.m, gpa, &gpu_st, ids, .last);
    defer _ = mlx.mlx_array_free(lg);
    for (0..6) |_| {
        const tok = try argmaxHost(lh);
        const nh = try extend(t.m, gpa, &host_st, &.{tok}, .last);
        _ = mlx.mlx_array_free(lh);
        lh = nh;
        var g = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(g);
        try mlx.check(mlx.mlx_argmax_axis(&g, lg, -1, false, mlx.gpuStream()));
        const ng = try extendIds(t.m, gpa, &gpu_st, .{ .gpu = g }, .last, null);
        _ = mlx.mlx_array_free(lg);
        lg = ng;
        const a = try hostF32(lh);
        defer gpa.free(a);
        const b = try hostF32(lg);
        defer gpa.free(b);
        for (a, b) |x, y| try testing.expectEqual(@as(u32, @bitCast(x)), @as(u32, @bitCast(y)));
    }
    try testing.expectEqualSlices(u32, host_st.hist.items, gpu_st.hist.items);
}

test "dsv41 fixture: DSpark rounds emit serial greedy; rollback and full accept leave serial state (DSV41_TINY)" {
    const root = std.mem.span(std.c.getenv("DSV41_TINY") orelse return error.SkipZigTest);
    const gpa = testing.allocator;
    var t = try Tiny.open(root, "repack", "fixture.safetensors");
    defer t.deinit();
    const m = t.m;
    try testing.expect(m.n_mtp > 0);
    const ids = try t.ids();
    defer gpa.free(ids);
    const prompt = ids[0..32];
    const N = 24;
    const B = m.ds_block;
    var serial: [N + 16]u32 = undefined;
    var st_s = try initState(m, gpa);
    defer st_s.deinit();
    const next_s = try serialGreedy(m, &st_s, prompt, N, &serial);

    var st_d = try initState(m, gpa);
    defer st_d.deinit();
    const first = try logitsHost(m, &st_d, prompt, .last);
    var tok = argmaxRow(first);
    gpa.free(first);
    var got: usize = 0;
    var rounds: usize = 0;
    var partial: usize = 0;
    var emitted: [N]u32 = undefined;
    while (got < N) {
        var r = try dsparkRound(m, gpa, &st_d, tok, N - got - 1);
        defer r.deinit(gpa);
        @memcpy(emitted[got .. got + r.tokens.len], r.tokens);
        got += r.tokens.len;
        rounds += 1;
        if (r.accepted < B and got < N) partial += 1;
        tok = r.next_token;
    }
    try testing.expectEqualSlices(u32, serial[0..N], &emitted);
    try testing.expectEqual(next_s, tok);
    try testing.expectEqual(st_s.n, st_d.n);
    try testing.expect(partial > 0); // the random head's drafts are mostly rejected

    // Every cache a rejected tail touched is back where serial decode left it.
    var ds = try draftRows(m, gpa, &st_s, tok, true);
    defer ds.deinit(gpa);
    var dd = try draftRows(m, gpa, &st_d, tok, true);
    defer dd.deinit(gpa);
    try expectRowsClose("draft after rollbacks", dd.logits, ds.logits, m.vocab);

    // A draft the trunk agrees with in full commits every row.
    var cont: [16]u32 = undefined;
    var st_c = try initState(m, gpa);
    defer st_c.deinit();
    var full_prompt: [64]u32 = undefined;
    @memcpy(full_prompt[0..prompt.len], prompt);
    @memcpy(full_prompt[prompt.len .. prompt.len + N], serial[0..N]);
    const after = try serialGreedy(m, &st_c, full_prompt[0 .. prompt.len + N], B + 1, &cont);
    const ids_full = try gpa.alloc(u32, B + 1);
    ids_full[0] = tok;
    @memcpy(ids_full[1..], cont[1 .. B + 1]);
    var inj: DsparkDraft = .{ .ids = ids_full, .len = B, .logits = try gpa.alloc(f32, 0), .confidence = try gpa.alloc(f32, 0) };
    defer inj.deinit(gpa);
    try testing.expectEqual(tok, cont[0]);
    var pending = try dsparkBeginWith(m, gpa, &st_d, tok, &inj);
    defer pending.deinit();
    var r = try dsparkFinish(m, gpa, &st_d, &pending, B, after);
    defer r.deinit(gpa);
    try testing.expectEqual(st_c.n, st_d.n);
    var dc = try draftRows(m, gpa, &st_c, after, true);
    defer dc.deinit(gpa);
    var dd2 = try draftRows(m, gpa, &st_d, after, true);
    defer dd2.deinit(gpa);
    try expectRowsClose("draft after full accept", dd2.logits, dc.logits, m.vocab);
}

test "dsv41 fixture: full-width copy rounds emit serial greedy and leave serial state (DSV41_TINY)" {
    const root = std.mem.span(std.c.getenv("DSV41_TINY") orelse return error.SkipZigTest);
    const gpa = testing.allocator;
    var t = try Tiny.open(root, "repack", "fixture.safetensors");
    defer t.deinit();
    const m = t.m;
    try testing.expect(m.n_mtp > 0);
    const ids = try t.ids();
    defer gpa.free(ids);
    const prompt = ids[0..32];
    const W = VERIFY_MAX_DRAFTS;
    const N = 3 * (W + 1);
    var serial: [N]u32 = undefined;
    var st_s = try initState(m, gpa);
    defer st_s.deinit();
    const next_s = try serialGreedy(m, &st_s, prompt, N, &serial);

    var st_d = try initState(m, gpa);
    defer st_d.deinit();
    const first = try logitsHost(m, &st_d, prompt, .last);
    var tok = argmaxRow(first);
    gpa.free(first);
    var got: usize = 0;
    var emitted: [N]u32 = undefined;
    // A copy that breaks after `good` drafts, then one the trunk takes whole, then stage rounds.
    for ([_]usize{ 8, W }) |good| {
        const ids_c = try gpa.alloc(u32, W + 1);
        ids_c[0] = tok;
        @memcpy(ids_c[1..], serial[got + 1 .. got + W + 1]);
        if (good < W) ids_c[good + 1] = (ids_c[good + 1] + 1) % @as(u32, @intCast(m.vocab));
        var copy: DsparkDraft = .{ .ids = ids_c, .len = W, .logits = &.{}, .confidence = &.{} };
        defer copy.deinit(gpa);
        var r = try dsparkRoundWith(m, gpa, &st_d, tok, &copy, N);
        defer r.deinit(gpa);
        try testing.expectEqual(@as(u32, @intCast(good)), r.accepted);
        @memcpy(emitted[got .. got + r.tokens.len], r.tokens);
        got += r.tokens.len;
        tok = r.next_token;
    }
    while (got < N) {
        var r = try dsparkRound(m, gpa, &st_d, tok, N - got - 1);
        defer r.deinit(gpa);
        @memcpy(emitted[got .. got + r.tokens.len], r.tokens);
        got += r.tokens.len;
        tok = r.next_token;
    }
    try testing.expectEqualSlices(u32, &serial, &emitted);
    try testing.expectEqual(next_s, tok);
    try testing.expectEqual(st_s.n, st_d.n);
    var ds = try draftRows(m, gpa, &st_s, tok, true);
    defer ds.deinit(gpa);
    var dd = try draftRows(m, gpa, &st_d, tok, true);
    defer dd.deinit(gpa);
    try expectRowsClose("draft after copy rounds", dd.logits, ds.logits, m.vocab);
}

test "dsv41 fixture: verifies cut to any prefix, plain steps between rounds, emit serial greedy (DSV41_TINY)" {
    const root = std.mem.span(std.c.getenv("DSV41_TINY") orelse return error.SkipZigTest);
    const gpa = testing.allocator;
    var t = try Tiny.open(root, "repack", "fixture.safetensors");
    defer t.deinit();
    const m = t.m;
    try testing.expect(m.n_mtp > 0);
    const ids = try t.ids();
    defer gpa.free(ids);
    const prompt = ids[0..32];
    const N = 28;
    var serial: [N + 16]u32 = undefined;
    var st_s = try initState(m, gpa);
    defer st_s.deinit();
    const next_s = try serialGreedy(m, &st_s, prompt, N, &serial);

    var st_d = try initState(m, gpa);
    defer st_d.deinit();
    const first = try logitsHost(m, &st_d, prompt, .last);
    var tok = argmaxRow(first);
    gpa.free(first);
    var got: usize = 0;
    var emitted: [N]u32 = undefined;
    // Drafts verified per round; null = a plain decode step on a GPU token, as the generator's skipped rounds run.
    const plan = [_]?usize{ 0, 2, null, null, 5, 1, null, 3, 0, 4 };
    var k: usize = 0;
    while (got < N) : (k += 1) {
        if (plan[k % plan.len]) |drafts| {
            var d = try dsparkDraft(m, gpa, &st_d, tok);
            defer d.deinit(gpa);
            for (d.confidence) |c| try testing.expect(std.math.isFinite(c));
            d.len = @min(drafts, d.len);
            var r = try dsparkRoundWith(m, gpa, &st_d, tok, &d, N - got - 1);
            defer r.deinit(gpa);
            @memcpy(emitted[got .. got + r.tokens.len], r.tokens);
            got += r.tokens.len;
            tok = r.next_token;
        } else {
            emitted[got] = tok;
            got += 1;
            const v: i32 = @intCast(tok);
            const g = mlx.mlx_array_new_data(&v, &[_]c_int{1}, 1, .int32);
            defer _ = mlx.mlx_array_free(g);
            const l = try extendIds(m, gpa, &st_d, .{ .gpu = g }, .last, null);
            defer _ = mlx.mlx_array_free(l);
            const row = try hostF32(l);
            defer gpa.free(row);
            tok = argmaxRow(row);
        }
    }
    try testing.expectEqualSlices(u32, serial[0..N], &emitted);
    try testing.expectEqual(next_s, tok);
    try testing.expectEqual(st_s.n, st_d.n);
    var ds = try draftRows(m, gpa, &st_s, tok, true);
    defer ds.deinit(gpa);
    var dd = try draftRows(m, gpa, &st_d, tok, true);
    defer dd.deinit(gpa);
    try expectRowsClose("draft after cut verifies and plain steps", dd.logits, ds.logits, m.vocab);
}

test "dsv41 fixture: bf16 activations stay within bf16 noise before routing can flip (DSV41_TINY)" {
    // From the first MoE on, a random tiny model's bf16-rounded router inputs
    // flip near-tied picks, each a large per-row change; layer 0's attention
    // carries the dtype plumbing without that chaos.
    const root = std.mem.span(std.c.getenv("DSV41_TINY") orelse return error.SkipZigTest);
    const gpa = testing.allocator;
    for ([_][]const u8{ "pipe", "repack" }) |pack| {
        var t = try Tiny.openAct(root, pack, "fixture.safetensors", .bfloat16);
        defer t.deinit();
        const ids = try t.ids();
        defer gpa.free(ids);
        var tr: Trace = .{ .gpa = gpa };
        defer tr.deinit();
        t.m.trace = &tr;
        var st = try initState(t.m, gpa);
        defer st.deinit();
        const logits = try logitsHost(t.m, &st, ids, .all);
        defer gpa.free(logits);
        t.m.trace = null;
        for (logits) |v| try testing.expect(std.math.isFinite(v));
        for (tr.items.items) |it| {
            if (!std.mem.eql(u8, it.name, "attn_0")) continue;
            const want = try t.host(it.name);
            defer gpa.free(want);
            const got = try hostF32(it.arr);
            defer gpa.free(got);
            var dot: f64 = 0;
            var gg: f64 = 0;
            var ww: f64 = 0;
            for (got, want) |a, b| {
                dot += @as(f64, a) * b;
                gg += @as(f64, a) * a;
                ww += @as(f64, b) * b;
            }
            const cos = dot / @sqrt(gg * ww);
            std.debug.print("{s} bf16 {s}: cos {d:.6}\n", .{ pack, it.name, cos });
            // bf16 noise flips a few fp8 window codes.
            try testing.expect(cos > 0.999);
        }
    }
}

test "dsv41 fixture: the QAT round-trips are bit-exact with the reference's, midpoints included (DSV41_TINY)" {
    const root = std.mem.span(std.c.getenv("DSV41_TINY") orelse return error.SkipZigTest);
    const gpa = testing.allocator;
    var fx = try resident.loadWeightsFile(gpa, root, "qat.safetensors");
    defer fx.deinit();
    var m: Dsv41Model = undefined;
    m.qat_off = false;
    m.cfg = .{};
    m.cfg.dsv4_rope_head_dim = 0; // no channel roped: the round trips alone
    m.rope_kernel = try buildKernel("dsv41_rope_tail", &.{ "x", "periods", "off", "scal" }, &.{"out"}, ROPE_TAIL_SOURCE, FP8_HEADER);
    defer _ = mlx.mlx_fast_metal_kernel_free(m.rope_kernel);
    var sc = Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    const x = fx.get("x").?;
    const periods = try sc.keep(mlx.mlx_array_new_data(&[_]f32{1}, &[_]c_int{1}, 1, .float32));
    const cases = .{ .{ "fp8_ue8m0_32", Qat.fp8_ue8m0 }, .{ "fp4_ue8m0_32", Qat.fp4_ue8m0 }, .{ "fp4_e4m3_16", Qat.fp4_e4m3 } };
    inline for (cases) |cs| {
        const got = try hostF32(try ropeQat(&sc, &m, x, periods, try sc.i(0), 0, cs[1], null));
        defer gpa.free(got);
        const want = try hostF32(fx.get(cs[0]).?);
        defer gpa.free(want);
        for (got, want) |a, b| try testing.expectEqual(@as(u32, @bitCast(b)), @as(u32, @bitCast(a)));
    }
}

test "dsv41 perplexity: non-overlapping windows of a token corpus through extend (DSV41_PPL)" {
    // DSV41_PPL = a pack dir, DSV41_PPL_TEXT = the corpus text (wikitext-2-raw test,
    // rows joined as stored). The head is dense unless MLX_SERVE_DSV41_HEAD8 is set to a value that does not start
    // with 0 (then 8-bit, as the server serves it). PipeNetwork's method: windows of 2048 tokens from the start, each scored
    // on its own 2047 next-token predictions.
    const dir = std.mem.span(std.c.getenv("DSV41_PPL") orelse return error.SkipZigTest);
    const text_path = std.mem.span(std.c.getenv("DSV41_PPL_TEXT") orelse return error.SkipZigTest);
    const max_win = if (std.c.getenv("DSV41_PPL_WINDOWS")) |v| try std.fmt.parseInt(usize, std.mem.span(v), 10) else std.math.maxInt(usize);
    const gpa = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const cfg = try testConfig(io, dir);
    var w = try loadPack(io, gpa, dir, false);
    defer w.deinit();
    const m = try init(gpa, &cfg, &w, mlx.gpuStream(), .{ .pack_dir = dir, .head_8bit = if (env.get(.MLX_SERVE_DSV41_HEAD8)) |v| v[0] != '0' else false });
    defer m.deinit();
    var tok = try @import("../../sdk/tokenizer/tokenizer.zig").loadTokenizer(io, gpa, dir);
    defer tok.deinit();
    const text = try std.Io.Dir.cwd().readFileAlloc(io, text_path, gpa, .limited(64 << 20));
    defer gpa.free(text);
    const ids = try tok.encode(gpa, text);
    defer gpa.free(ids);
    const seq = 2048;
    const n_win = @min(ids.len / seq, max_win);
    std.debug.print("[ppl] {d} tokens, {d} windows x {d}\n", .{ ids.len, n_win, seq });
    var nll_sum: f64 = 0;
    var scored: usize = 0;
    for (0..n_win) |win| {
        const wi = ids[win * seq ..][0..seq];
        var st = try initState(m, gpa);
        defer st.deinit();
        const logits = try extend(m, gpa, &st, wi, .all); // [seq, V] f32
        defer _ = mlx.mlx_array_free(logits);
        var sc = Scope.init(gpa, m.s);
        defer sc.deinit();
        const pred = try sc.slice(logits, 0, 0, seq - 1);
        var lo = mlx.mlx_array_new();
        const lse = try sc.res(mlx.mlx_logsumexp_axis(&lo, pred, -1, false, sc.s), &lo);
        const next = try sc.reshape(try sc.keep(mlx.mlx_array_new_data(wi[1..].ptr, &[_]c_int{seq - 1}, 1, .uint32)), &.{ seq - 1, 1 });
        const picked = try sc.reshape(try sc.takeAlong(pred, next, -1), &.{seq - 1});
        var so = mlx.mlx_array_new();
        const total = try sc.res(mlx.mlx_sum(&so, try sc.sub(lse, picked), false, sc.s), &so);
        try mlx.check(mlx.mlx_array_eval(total));
        const v: f64 = (mlx.mlx_array_data_float32(total) orelse return error.NoData)[0];
        nll_sum += v;
        scored += seq - 1;
        std.debug.print("[ppl] window {d}: nll {d:.4} ppl so far {d:.4}\n", .{ win, v, @exp(nll_sum / @as(f64, @floatFromInt(scored))) });
    }
    std.debug.print("[ppl] perplexity {d:.4} over {d} tokens\n", .{ @exp(nll_sum / @as(f64, @floatFromInt(scored))), scored });
}

/// A layer whose FFN is random banks, routed at `bits` and shared at 8 bits
/// (affine, or mxfp8 as the iQ packs ship it), for the fused FFN's tests.
const FfnFixture = struct {
    sc: Scope,
    m: Dsv41Model,
    ly: Layer,
    dq: [4]A, // f32 dequantized: routed gate+up, routed down, shared gate+up, shared down

    fn init(gpa: std.mem.Allocator, E: c_int, d: c_int, inter: c_int, bits: u32, shared_mode: params.QuantMode) !*FfnFixture {
        const f = try gpa.create(FfnFixture);
        errdefer gpa.destroy(f);
        f.sc = Scope.init(gpa, mlx.gpuStream());
        f.m = undefined;
        f.m.dec = .{};
        f.m.cfg = .{};
        f.m.cfg.dsv4_swiglu_limit = 10;
        f.m.lhs_gu = none;
        f.m.moe_gu_kernel = try buildKernel("dsv41_moe_gu", &MOE_GU_INS, &.{"out"}, MOE_GU_SOURCE, MOE_HEADER);
        f.m.moe_dn_kernel = try buildKernel("dsv41_moe_dn", &MOE_DN_INS, &.{"out"}, MOE_DN_SOURCE, MOE_HEADER);
        f.m.moe_act_kernel = try buildKernel("dsv41_moe_act", &MOE_ACT_INS, &.{"out"}, MOE_ACT_SOURCE, "");
        f.m.moe_combine_kernel = try buildKernel("dsv41_moe_combine", &MOE_COMBINE_INS, &.{"out"}, MOE_COMBINE_SOURCE, "");
        f.m.act = .bfloat16;
        f.ly = undefined;
        var key = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(key);
        try mlx.check(mlx.mlx_random_key(&key, 11));
        const shapes = [_][3]c_int{ .{ E, 2 * inter, d }, .{ E, d, inter }, .{ 1, 2 * inter, d }, .{ 1, d, inter } };
        var q: [4]Lin = undefined;
        for (shapes, 0..) |sh, j| {
            const b: u32 = if (j < 2) bits else 8;
            const mode: params.QuantMode = if (j < 2) .affine else shared_mode;
            const gs: u32 = if (mode == .mxfp8) 32 else 64;
            var w = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(w);
            try mlx.check(mlx.mlx_random_normal(&w, &sh, 3, .bfloat16, 0, 0.02, key, f.sc.s));
            var qv = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(qv);
            try mlx.check(mlx.mlx_quantize(&qv, w, mlx.mlx_optional_int.some(@intCast(gs)), mlx.mlx_optional_int.some(@intCast(b)), mode.cstr(), none, f.sc.s));
            var t: [3]A = .{ none, none, none };
            const n = mlx.mlx_vector_array_size(qv);
            for (t[0..n], 0..) |*a, i| {
                a.* = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_vector_array_get(a, qv, i));
                _ = try f.sc.keep(a.*);
                if (j >= 2) a.* = try f.sc.reshape(a.*, mlx.getShape(a.*)[1..]); // the shared linears are 2-D
            }
            try evalAll(t[0..n]);
            q[j] = .{ .w = t[0], .s = t[1], .b = t[2], .qp = .{ .bits = b, .group_size = gs, .mode = mode } };
            var o = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_dequantize(&o, t[0], t[1], t[2], mlx.mlx_optional_int.some(@intCast(gs)), mlx.mlx_optional_int.some(@intCast(b)), mode.cstr(), none, .{ .value = .float32, .has_value = true }, f.sc.s));
            f.dq[j] = try f.sc.keep(o);
        }
        f.ly.experts = .{ .gate = .{ .w = none }, .up = .{ .w = none }, .down = bankOf(q[1]), .gu = bankOf(q[0]) };
        f.ly.shared_gu = q[2];
        f.ly.shared = .{ .{ .w = none }, .{ .w = none }, q[3] };
        return f;
    }

    fn deinit(f: *FfnFixture, gpa: std.mem.Allocator) void {
        _ = mlx.mlx_fast_metal_kernel_free(f.m.moe_gu_kernel);
        _ = mlx.mlx_fast_metal_kernel_free(f.m.moe_dn_kernel);
        _ = mlx.mlx_fast_metal_kernel_free(f.m.moe_act_kernel);
        _ = mlx.mlx_fast_metal_kernel_free(f.m.moe_combine_kernel);
        f.sc.deinit();
        gpa.destroy(f);
    }

    /// The composed path the FFN region takes without the kernels.
    fn composed(f: *FfnFixture, h: A, idx: A, wts: A, x1: A, sp: *const Split) !A {
        return hcExpand(&f.sc, x1, try withShared(&f.sc, &f.m, &f.ly, h, try routed(&f.sc, &f.m, &f.ly, h, idx, wts)), sp);
    }
};

test "dsv41 ffn decode: the two kernels are no further from f32 truth than the composed path, every routed width, affine and mxfp8 shared" {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const k = 6;
    const d = 512;
    const inter = 384;
    for ([_]u32{ 2, 3, 4, 8 }) |bits| for ([_]params.QuantMode{ .affine, .mxfp8 }) |smode| {
        const f = try FfnFixture.init(gpa, 16, d, inter, bits, smode);
        defer f.deinit(gpa);
        const sc = &f.sc;
        var key = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(key);
        try mlx.check(mlx.mlx_random_key(&key, 3));
        var hx = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_random_normal(&hx, &[_]c_int{ 1, d }, 2, .bfloat16, 0, 1, key, sc.s));
        const h = try sc.keep(hx);
        const idx = try sc.keep(mlx.mlx_array_new_data(&[_]u32{ 3, 0, 15, 12, 5, 9 }, &[_]c_int{ 1, k }, 2, .uint32));
        const wts = try sc.keep(mlx.mlx_array_new_data(&[_]f32{ 0.9, 0.4, 0.31, 0.2, 0.12, 0.05 }, &[_]c_int{ 1, k }, 2, .float32));
        // A zero stream with post[0] = 1: stream 0 of the result is the FFN output rounded once.
        const sp: Split = .{
            .pre = none,
            .post = try sc.keep(mlx.mlx_array_new_data(&[_]f32{ 1, 0.5, 2, -1 }, &[_]c_int{ 1, 4 }, 2, .float32)),
            .comb = try sc.keep(mlx.mlx_array_new_data(&[_]f32{ 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6 }, &[_]c_int{ 1, 4, 4 }, 3, .float32)),
        };
        const zero = try sc.zeros(&.{ 1, 4, d }, .bfloat16);
        const fused = (try ffnDecode(sc, &f.m, &f.ly, h, idx, wts, zero, &sp)).?;
        const comp = try f.composed(h, idx, wts, zero, &sp);
        // f32 truth over the dequantized weights.
        const flat = try sc.reshape(idx, &.{k});
        const hf = try sc.reshape(try sc.astype(h, .float32), &.{ d, 1 });
        const hu = try sc.reshape(try sc.matmul(try sc.take(f.dq[0], flat, 0), hf), &.{ k, 2 * inter });
        const a32 = try sc.mul(try clampedSwiglu(sc, try sc.slice(hu, 1, 0, inter), try sc.slice(hu, 1, inter, 2 * inter), 10), try sc.reshape(wts, &.{ k, 1 }));
        const routed_t = try sc.sum(try sc.matmul(try sc.take(f.dq[1], flat, 0), try sc.reshape(a32, &.{ k, inter, 1 })), 0, false);
        const su = try sc.reshape(try sc.matmul(f.dq[2], hf), &.{ 1, 2 * inter });
        const s32 = try clampedSwiglu(sc, try sc.slice(su, 1, 0, inter), try sc.slice(su, 1, inter, 2 * inter), 10);
        const truth = try sc.add(try sc.reshape(routed_t, &.{ 1, d }), try sc.matmul(s32, try sc.t2(f.dq[3])));
        const fo = try hostF32(try sc.slice(fused, 1, 0, 1));
        defer gpa.free(fo);
        const co = try hostF32(try sc.slice(comp, 1, 0, 1));
        defer gpa.free(co);
        const t = try hostF32(truth);
        defer gpa.free(t);
        var ef: f64 = 0;
        var ec: f64 = 0;
        var tt: f64 = 0;
        for (fo, co, t) |a, b, r| {
            ef += (a - r) * (a - r);
            ec += (b - r) * (b - r);
            tt += r * r;
        }
        std.debug.print("bits {d}, shared {s}: fused-truth {e:.2}, composed-truth {e:.2} (rel rms)\n", .{ bits, @tagName(smode), @sqrt(ef / tt), @sqrt(ec / tt) });
        try testing.expect(@sqrt(ef / tt) < 1e-2);
        try testing.expect(@sqrt(ef) <= 1.25 * @sqrt(ec) + 1e-4 * @sqrt(tt));
        // The other streams: post and comb exactly as `hcExpand` applies them.
        var sx = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_random_normal(&sx, &[_]c_int{ 1, 4, d }, 3, .bfloat16, 0, 1, key, sc.s));
        const x1 = try sc.keep(sx);
        const y0 = try sc.astype(try sc.slice(fused, 1, 0, 1), .bfloat16); // [1, 1, d]
        const want = try hostF32(try hcExpand(sc, x1, try sc.reshape(y0, &.{ 1, d }), &sp));
        defer gpa.free(want);
        const got = try hostF32((try ffnDecode(sc, &f.m, &f.ly, h, idx, wts, x1, &sp)).?);
        defer gpa.free(got);
        for (got, want) |a, b| try testing.expectEqual(@as(u32, @bitCast(b)), @as(u32, @bitCast(a)));
    };
}

/// A GGUF expert bank [E, N, row bytes] of `ty` from its fixture blocks (row r of expert e, block j: fixture block
/// (r + 2 e + j + salt) % 4) and its f32 weights.
fn ggufTestBank(comptime ty: gguf_kernels.GgmlType, sc: *Scope, E: usize, N: usize, K: usize, salt: usize) !struct { b: Bank, dq: A } {
    const gpa = testing.allocator;
    const quants = @import("../../sdk/quant/gguf/quants.zig");
    const data = @embedFile("../../sdk/quant/gguf/fixtures/" ++ @tagName(ty) ++ ".bin");
    const be = ty.blockElems();
    const bb = ty.blockBytes();
    const nb = K / be;
    const raw = try gpa.alloc(u8, E * N * nb * bb);
    defer gpa.free(raw);
    const want = try gpa.alloc(f32, E * N * K);
    defer gpa.free(want);
    var blk: [4][256]f32 = undefined;
    for (0..4) |i| try quants.dequantize(ty, data[i * bb ..][0..bb], blk[i][0..be]);
    for (0..E) |e| for (0..N) |r| for (0..nb) |j| {
        const f = (r + 2 * e + j + salt) % 4;
        @memcpy(raw[((e * N + r) * nb + j) * bb ..][0..bb], data[f * bb ..][0..bb]);
        @memcpy(want[(e * N + r) * K + j * be ..][0..be], blk[f][0..be]);
    };
    const rb = gguf_kernels.rowBytes(ty, K);
    const stored = try gpa.alloc(u8, E * N * rb);
    defer gpa.free(stored);
    if (gguf_kernels.isSplit(ty, K)) gguf_kernels.packRows(ty, K, stored, raw) else @memcpy(stored, raw);
    const w = try sc.keep(mlx.mlx_array_new_data(stored.ptr, &[_]c_int{ ci(E), ci(N), ci(rb) }, 3, .uint8));
    const sent = try sc.keep(try gguf_kernels.sentinel(.{ .ty = ty }, sc.s));
    const dq = try sc.keep(mlx.mlx_array_new_data(want.ptr, &[_]c_int{ ci(E), ci(N), ci(K) }, 3, .float32));
    try evalAll(&.{ w, dq });
    return .{ .b = .{ .w = w, .s = sent, .qp = .{ .bits = 0, .group_size = 0, .mode = .gguf } }, .dq = dq };
}

test "dsv41 ffn decode, GGUF experts: the two kernels are no further from f32 truth than the composed path, one row and a verify block, IQ and legacy banks, 5- and 8-bit shared" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const k = 6;
    const d = 1024;
    const inter = 256;
    const E = 16;
    // Rows 0 and 1 share experts 3 and 12.
    const all_idx = [_]u32{ 3, 0, 15, 12, 5, 9, 3, 7, 1, 12, 2, 8, 14, 13, 11, 10, 6, 4 };
    const all_wts = [_]f32{ 0.9, 0.4, 0.31, 0.2, 0.12, 0.05, 0.7, 0.5, 0.3, 0.25, 0.1, 0.02, 0.6, 0.6, 0.2, 0.15, 0.1, 0.08 };
    // post[l][0] = 1 over a zero stream: stream 0 of row l is its FFN output rounded once.
    const all_post = [_]f32{ 1, 0.5, 2, -1, 1, -0.25, 1.5, 0.75, 1, 2, -1, 0.5 };
    var all_comb: [3 * 16]f32 = undefined;
    for (&all_comb, 0..) |*c, i| c.* = 0.1 * @as(f32, @floatFromInt(i % 17)) - 0.3;
    const Case = struct { gate: gguf_kernels.GgmlType, down: gguf_kernels.GgmlType, sbits: u32 };
    inline for ([_]Case{ .{ .gate = .iq2_xxs, .down = .iq1_m, .sbits = 5 }, .{ .gate = .iq2_xs, .down = .iq1_m, .sbits = 8 }, .{ .gate = .q8_0, .down = .q4_0, .sbits = 5 } }) |cs| {
        const f = try FfnFixture.init(gpa, E, d, inter, 4, .affine);
        defer f.deinit(gpa);
        const sc = &f.sc;
        const g = try ggufTestBank(cs.gate, sc, E, inter, d, 0);
        const u = try ggufTestBank(cs.gate, sc, E, inter, d, 1);
        const dn = try ggufTestBank(cs.down, sc, E, d, inter, 2);
        f.ly.experts = .{ .gate = g.b, .up = u.b, .down = dn.b };
        // The shared expert requantized at `sbits` group 32, as the Coder's Q5_K transcode lands.
        var sq: [2]Lin = undefined;
        for ([_]A{ f.dq[2], f.dq[3] }, &sq, 2..) |w32, *l, j| {
            var qv = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(qv);
            try mlx.check(mlx.mlx_quantize(&qv, try sc.astype(w32, .bfloat16), mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(@intCast(cs.sbits)), "affine", none, sc.s));
            var t: [3]A = undefined;
            for (&t, 0..) |*a, i| {
                a.* = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_vector_array_get(a, qv, i));
                _ = try sc.keep(a.*);
            }
            l.* = .{ .w = t[0], .s = t[1], .b = t[2], .qp = .{ .bits = cs.sbits, .group_size = 32, .mode = .affine } };
            var o = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_dequantize(&o, t[0], t[1], t[2], mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(@intCast(cs.sbits)), "affine", none, .{ .value = .float32, .has_value = true }, sc.s));
            f.dq[j] = try sc.keep(o);
        }
        f.ly.shared_gu = sq[0];
        f.ly.shared = .{ .{ .w = none }, .{ .w = none }, sq[1] };
        var key = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(key);
        try mlx.check(mlx.mlx_random_key(&key, 5));
        for ([_]c_int{ 1, 3 }) |L| {
            const n: usize = @intCast(L);
            var hx = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_random_normal(&hx, &[_]c_int{ L, d }, 2, .bfloat16, 0, 1, key, sc.s));
            const h = try sc.keep(hx);
            const idx = try sc.keep(mlx.mlx_array_new_data(&all_idx, &[_]c_int{ L, k }, 2, .uint32));
            const wts = try sc.keep(mlx.mlx_array_new_data(&all_wts, &[_]c_int{ L, k }, 2, .float32));
            const sp: Split = .{
                .pre = none,
                .post = try sc.keep(mlx.mlx_array_new_data(&all_post, &[_]c_int{ L, 4 }, 2, .float32)),
                .comb = try sc.keep(mlx.mlx_array_new_data(&all_comb, &[_]c_int{ L, 4, 4 }, 3, .float32)),
            };
            const zero = try sc.zeros(&.{ L, 4, d }, .bfloat16);
            const fused = (try ffnDecode(sc, &f.m, &f.ly, h, idx, wts, zero, &sp)).?;
            const comp = try f.composed(h, idx, wts, zero, &sp);
            var truth_rows: [3]A = undefined;
            for (truth_rows[0..n], 0..) |*tr, l| {
                const li = l;
                const flat = try sc.reshape(try sc.slice(idx, 0, li, li + 1), &.{k});
                const wl = try sc.reshape(try sc.slice(wts, 0, li, li + 1), &.{ k, 1 });
                const hf = try sc.reshape(try sc.astype(try sc.slice(h, 0, li, li + 1), .float32), &.{ d, 1 });
                const gt = try sc.reshape(try sc.matmul(try sc.take(g.dq, flat, 0), hf), &.{ k, inter });
                const ut = try sc.reshape(try sc.matmul(try sc.take(u.dq, flat, 0), hf), &.{ k, inter });
                const a32 = try sc.mul(try clampedSwiglu(sc, gt, ut, 10), wl);
                const routed_t = try sc.sum(try sc.matmul(try sc.take(dn.dq, flat, 0), try sc.reshape(a32, &.{ k, inter, 1 })), 0, false);
                const su = try sc.reshape(try sc.matmul(f.dq[2], hf), &.{ 1, 2 * inter });
                const s32 = try clampedSwiglu(sc, try sc.slice(su, 1, 0, inter), try sc.slice(su, 1, inter, 2 * inter), 10);
                tr.* = try sc.add(try sc.reshape(routed_t, &.{ 1, d }), try sc.matmul(s32, try sc.t2(f.dq[3])));
            }
            const truth = try sc.concat(truth_rows[0..n], 0);
            const fo = try hostF32(try sc.slice(fused, 1, 0, 1));
            defer gpa.free(fo);
            const co = try hostF32(try sc.slice(comp, 1, 0, 1));
            defer gpa.free(co);
            const t = try hostF32(truth);
            defer gpa.free(t);
            var ef: f64 = 0;
            var ec: f64 = 0;
            var tt: f64 = 0;
            for (fo, co, t) |a, b, r| {
                ef += (a - r) * (a - r);
                ec += (b - r) * (b - r);
                tt += r * r;
            }
            std.debug.print("{s}/{s}, shared {d}-bit, {d} rows: fused-truth {e:.2}, composed-truth {e:.2} (rel rms)\n", .{ @tagName(cs.gate), @tagName(cs.down), cs.sbits, L, @sqrt(ef / tt), @sqrt(ec / tt) });
            try testing.expect(@sqrt(ef / tt) < 1e-2);
            try testing.expect(@sqrt(ef) <= 1.25 * @sqrt(ec) + 1e-4 * @sqrt(tt));
            // The other streams: post and comb exactly as `hcExpand` applies them.
            var sx = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_random_normal(&sx, &[_]c_int{ L, 4, d }, 3, .bfloat16, 0, 1, key, sc.s));
            const x1 = try sc.keep(sx);
            const y0 = try sc.astype(try sc.slice(fused, 1, 0, 1), .bfloat16);
            const want = try hostF32(try hcExpand(sc, x1, try sc.reshape(y0, &.{ L, d }), &sp));
            defer gpa.free(want);
            const got = try hostF32((try ffnDecode(sc, &f.m, &f.ly, h, idx, wts, x1, &sp)).?);
            defer gpa.free(got);
            for (got, want) |a, b| try testing.expectEqual(@as(u32, @bitCast(b)), @as(u32, @bitCast(a)));
        }
    }
}

test "dsv41 ffn prefill: the sorted-gather MoE with its activation and combine kernels is no further from f32 truth than the composed path at 2048 rows, every routed width" {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const L = 2048;
    const k = 6;
    const d = 512;
    const inter = 384;
    const E = 16;
    for ([_]u32{ 2, 3, 4, 8 }) |bits| {
        const f = try FfnFixture.init(gpa, E, d, inter, bits, .affine);
        defer f.deinit(gpa);
        const sc = &f.sc;
        var key = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(key);
        try mlx.check(mlx.mlx_random_key(&key, 7));
        var hx = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_random_normal(&hx, &[_]c_int{ L, d }, 2, .bfloat16, 0, 1, key, sc.s));
        const h = try sc.keep(hx);
        // Skewed routing (higher experts draw more rows), k distinct experts a row, weights in (0.05, 1.05).
        var rng = std.Random.DefaultPrng.init(bits);
        var ids: [L * k]u32 = undefined;
        var ws: [L * k]f32 = undefined;
        for (0..L) |l| {
            var used: [E]bool = @splat(false);
            var j: usize = 0;
            while (j < k) {
                const e: usize = @min(E - 1, @as(usize, @intFromFloat(@sqrt(rng.random().float(f32)) * E)));
                if (used[e]) continue;
                used[e] = true;
                ids[l * k + j] = @intCast(e);
                ws[l * k + j] = 0.05 + rng.random().float(f32);
                j += 1;
            }
        }
        const idx = try sc.keep(mlx.mlx_array_new_data(&ids, &[_]c_int{ L, k }, 2, .uint32));
        const wts = try sc.keep(mlx.mlx_array_new_data(&ws, &[_]c_int{ L, k }, 2, .float32));
        const fused = try moePrefill(sc, &f.m, &f.ly, h, idx, wts, try shared(sc, &f.m, &f.ly, h));
        const comp = try withShared(sc, &f.m, &f.ly, h, try routed(sc, &f.m, &f.ly, h, idx, wts));
        // f32 truth over the dequantized weights: every expert on every row, the picks gathered.
        const hf = try sc.astype(h, .float32);
        const hu = try sc.matmul(hf, try sc.transpose(f.dq[0], &.{ 0, 2, 1 })); // [E, L, 2 inter]
        const a32 = try clampedSwiglu(sc, try sc.slice(hu, -1, 0, inter), try sc.slice(hu, -1, inter, 2 * inter), 10);
        const dn = try sc.transpose(try sc.matmul(a32, try sc.transpose(f.dq[1], &.{ 0, 2, 1 })), &.{ 1, 0, 2 }); // [L, E, d]
        const picked = try sc.takeAlong(dn, try sc.reshape(idx, &.{ L, k, 1 }), 1); // [L, k, d]
        const routed_t = try sc.sum(try sc.mul(picked, try sc.reshape(wts, &.{ L, k, 1 })), 1, false);
        const su = try sc.matmul(hf, try sc.t2(f.dq[2]));
        const s32 = try clampedSwiglu(sc, try sc.slice(su, -1, 0, inter), try sc.slice(su, -1, inter, 2 * inter), 10);
        const truth = try sc.add(routed_t, try sc.matmul(s32, try sc.t2(f.dq[3])));
        const fo = try hostF32(fused);
        defer gpa.free(fo);
        const co = try hostF32(comp);
        defer gpa.free(co);
        const t = try hostF32(truth);
        defer gpa.free(t);
        var ef: f64 = 0;
        var ec: f64 = 0;
        var tt: f64 = 0;
        for (fo, co, t) |a, b, r| {
            ef += (a - r) * (a - r);
            ec += (b - r) * (b - r);
            tt += r * r;
        }
        std.debug.print("bits {d}: prefill-truth {e:.2}, composed-truth {e:.2} (rel rms), nax {any}\n", .{ bits, @sqrt(ef / tt), @sqrt(ec / tt), verify_qmm_nax.verifyQmmNaxAvailable() });
        try testing.expect(@sqrt(ef / tt) < 1e-2);
        try testing.expect(@sqrt(ef) <= 1.25 * @sqrt(ec) + 1e-4 * @sqrt(tt));
    }
}

test "dsv41 ffn prefill, GGUF experts: the matrix units' fused gate+up and down stay within twice the per-pair gathers' distance from f32 truth" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const L = 256;
    const k = 6;
    const d = 1024;
    const inter = 256;
    const E = 16;
    const f = try FfnFixture.init(gpa, E, d, inter, 4, .affine);
    defer f.deinit(gpa);
    const sc = &f.sc;
    const g = try ggufTestBank(.iq2_xxs, sc, E, inter, d, 0);
    const u = try ggufTestBank(.iq2_xxs, sc, E, inter, d, 1);
    const dn = try ggufTestBank(.iq2_xs, sc, E, d, inter, 2);
    f.ly.experts = .{ .gate = g.b, .up = u.b, .down = dn.b };
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, 9));
    var hx = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_random_normal(&hx, &[_]c_int{ L, d }, 2, .bfloat16, 0, 1, key, sc.s));
    const h = try sc.keep(hx);
    var rng = std.Random.DefaultPrng.init(21);
    var ids: [L * k]u32 = undefined;
    var ws: [L * k]f32 = undefined;
    for (0..L) |l| {
        var used: [E]bool = @splat(false);
        var j: usize = 0;
        while (j < k) {
            const e: usize = @min(E - 1, @as(usize, @intFromFloat(@sqrt(rng.random().float(f32)) * E)));
            if (used[e]) continue;
            used[e] = true;
            ids[l * k + j] = @intCast(e);
            ws[l * k + j] = 0.05 + rng.random().float(f32);
            j += 1;
        }
    }
    const idx = try sc.keep(mlx.mlx_array_new_data(&ids, &[_]c_int{ L, k }, 2, .uint32));
    const wts = try sc.keep(mlx.mlx_array_new_data(&ws, &[_]c_int{ L, k }, 2, .float32));
    const fused = try moePrefill(sc, &f.m, &f.ly, h, idx, wts, try shared(sc, &f.m, &f.ly, h));
    const comp = try withShared(sc, &f.m, &f.ly, h, try routed(sc, &f.m, &f.ly, h, idx, wts));
    const hf = try sc.astype(h, .float32);
    const gt = try sc.matmul(hf, try sc.transpose(g.dq, &.{ 0, 2, 1 })); // [E, L, inter]
    const ut = try sc.matmul(hf, try sc.transpose(u.dq, &.{ 0, 2, 1 }));
    const a32 = try clampedSwiglu(sc, gt, ut, 10);
    const dt = try sc.transpose(try sc.matmul(a32, try sc.transpose(dn.dq, &.{ 0, 2, 1 })), &.{ 1, 0, 2 }); // [L, E, d]
    const picked = try sc.takeAlong(dt, try sc.reshape(idx, &.{ L, k, 1 }), 1);
    const routed_t = try sc.sum(try sc.mul(picked, try sc.reshape(wts, &.{ L, k, 1 })), 1, false);
    const su = try sc.matmul(hf, try sc.t2(f.dq[2]));
    const s32 = try clampedSwiglu(sc, try sc.slice(su, -1, 0, inter), try sc.slice(su, -1, inter, 2 * inter), 10);
    const truth = try sc.add(routed_t, try sc.matmul(s32, try sc.t2(f.dq[3])));
    const fo = try hostF32(fused);
    defer gpa.free(fo);
    const co = try hostF32(comp);
    defer gpa.free(co);
    const t = try hostF32(truth);
    defer gpa.free(t);
    var ef: f64 = 0;
    var ec: f64 = 0;
    var tt: f64 = 0;
    for (fo, co, t) |a, b, r| {
        ef += (a - r) * (a - r);
        ec += (b - r) * (b - r);
        tt += r * r;
    }
    std.debug.print("gguf prefill: fused-truth {e:.2}, per-pair-truth {e:.2} (rel rms)\n", .{ @sqrt(ef / tt), @sqrt(ec / tt) });
    try testing.expect(@sqrt(ef / tt) < 1e-2);
    // The matrix units take the decoded weights in bf16; the per-pair gathers multiply them in f32.
    try testing.expect(@sqrt(ef) <= 2 * @sqrt(ec) + 1e-4 * @sqrt(tt));
}

test "dsv41 bench: one-token FFN as a dependent chain, composed vs kernels (DSV41_BENCH_MOEK)" {
    // DSV41_BENCH_MOEK = "<gate/up bits><down bits>[m]", e.g. 23; the shared expert is 8-bit, mxfp8 with `m`.
    const spec = std.mem.span(std.c.getenv("DSV41_BENCH_MOEK") orelse return error.SkipZigTest);
    const gpa = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const iou = @import("../../sdk/util/io_util.zig");
    const E = 384;
    const d = 5120;
    const inter = 2304;
    const k = 6;
    const wb = [2]u32{ if (spec.len >= 2) spec[0] - '0' else 2, if (spec.len >= 2) spec[1] - '0' else 3 };
    const smode: params.QuantMode = if (std.mem.endsWith(u8, spec, "m")) .mxfp8 else .affine;
    const f = try FfnFixture.init(gpa, E, d, inter, wb[0], smode);
    defer f.deinit(gpa);
    if (wb[1] != wb[0]) {
        const g = try FfnFixture.init(gpa, E, d, inter, wb[1], smode);
        defer g.deinit(gpa);
        f.ly.experts.down = g.ly.experts.down;
        for ([_]A{ g.ly.experts.down.w, g.ly.experts.down.s, g.ly.experts.down.b }) |a| {
            var o = mlx.mlx_array_new();
            _ = mlx.mlx_array_set(&o, a);
            _ = try f.sc.keep(o);
        }
    }
    const sc = &f.sc;
    var rng = std.Random.DefaultPrng.init(3);
    const wts = try sc.keep(mlx.mlx_array_new_data(&[_]f32{ 0.3, 0.2, 0.2, 0.1, 0.1, 0.1 }, &[_]c_int{ 1, k }, 2, .float32));
    const sp: Split = .{
        .pre = none,
        .post = try sc.keep(mlx.mlx_array_new_data(&[_]f32{ 1, 0.5, 0.5, 0.5 }, &[_]c_int{ 1, 4 }, 2, .float32)),
        .comb = try sc.keep(mlx.mlx_array_new_data(&[_]f32{ 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25 }, &[_]c_int{ 1, 4, 4 }, 3, .float32)),
    };
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, 5));
    const steps = 200;
    for (0..2) |arm| for (0..3) |_| {
        var x0 = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_random_normal(&x0, &[_]c_int{ 1, 4, d }, 3, .bfloat16, 0, 1, key, sc.s));
        var x = try sc.keep(x0);
        try evalAll(&.{x});
        var ids: [steps][k]u32 = undefined;
        for (&ids) |*r| for (r) |*v| {
            v.* = rng.random().uintLessThan(u32, E);
        };
        const t0 = iou.nowUsMonotonic(io);
        for (&ids) |*r| {
            const idx = try sc.keep(mlx.mlx_array_new_data(r, &[_]c_int{ 1, k }, 2, .uint32));
            const h = try sc.reshape(try sc.slice(x, 1, 0, 1), &.{ 1, d });
            x = if (arm == 1) (try ffnDecode(sc, &f.m, &f.ly, h, idx, wts, x, &sp)).? else try f.composed(h, idx, wts, x, &sp);
        }
        try evalAll(&.{x});
        const us = @as(f64, @floatFromInt(iou.nowUsMonotonic(io) - t0)) / steps;
        std.debug.print("[moek] {s} {d}/{d}-bit + {s} shared: {d:.1} us/token-layer\n", .{ if (arm == 1) "kernels " else "composed", wb[0], wb[1], @tagName(smode), us });
    };
}

test "dsv41 topk: the kernel picks the k largest of each row in index order, ties to the lower index" {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = testing.allocator;
    var sc = Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    var m: Dsv41Model = undefined;
    m.topk_kernel = try buildKernel("dsv41_topk", &.{"x"}, &.{"out"}, TOPK_SOURCE, TOPK_HEADER);
    defer _ = mlx.mlx_fast_metal_kernel_free(m.topk_kernel);
    var prng = std.Random.DefaultPrng.init(7);
    const r = prng.random();
    // The width a small GPU's probe settles on picks what 1024 threads pick.
    for ([_]usize{ 1024, 256 }) |tg| for ([_][2]usize{ .{ 3, 3 }, .{ 100, 7 }, .{ 4100, 512 }, .{ 8192, 512 }, .{ 70000, 512 }, .{ 600, 600 } }) |nk| {
        m.topk_tg = tg;
        const n, const k = nk;
        const rows = 2;
        const v = try gpa.alloc(f32, rows * n);
        defer gpa.free(v);
        // Row 0 distinct values with some -inf; row 1 coarse values, so many ties.
        for (v[0..n], 0..) |*x, i| x.* = if (i % 13 == 4) -std.math.inf(f32) else r.float(f32) * 2 - 1;
        for (v[n..], 0..) |*x, i| x.* = @floatFromInt(@as(i32, @intCast((i * 7919) % 5)) - 2);
        const x = try sc.keep(mlx.mlx_array_new_data(v.ptr, &[_]c_int{ rows, ci(n) }, 2, .float32));
        const got = try hostI32(try topkRows(&sc, &m, x, k));
        defer gpa.free(got);
        for (0..rows) |row| {
            const vals = v[row * n ..][0..n];
            // The reference: indices sorted by value descending, then index ascending; its first k, in index order.
            const order = try gpa.alloc(u32, n);
            defer gpa.free(order);
            for (order, 0..) |*o, i| o.* = @intCast(i);
            std.mem.sort(u32, order, vals, struct {
                fn lt(c: []const f32, a: u32, b: u32) bool {
                    return c[a] > c[b] or (c[a] == c[b] and a < b);
                }
            }.lt);
            const want = order[0..k];
            std.mem.sort(u32, want, {}, std.sort.asc(u32));
            for (want, got[row * k ..][0..k]) |w, g| try testing.expectEqual(@as(i32, @intCast(w)), g);
        }
    };
}

test "dsv41 topk: a threadgroup the GPU refuses is halved until the kernel launches" {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu()) return error.SkipZigTest;
    mlx.installErrorHandler();
    var m: Dsv41Model = undefined;
    m.s = mlx.gpuStream();
    m.topk_kernel = try buildKernel("dsv41_topk", &.{"x"}, &.{"out"}, TOPK_SOURCE, TOPK_HEADER);
    defer _ = mlx.mlx_fast_metal_kernel_free(m.topk_kernel);
    m.topk_tg = 4096; // above any Metal cap
    try probeTopkThreads(testing.allocator, &m);
    try testing.expect(m.topk_tg >= 32 and m.topk_tg <= 1024 and m.topk_tg % 32 == 0);
}

test "dsv41 index scores: the matrix kernel scores what the scalar kernel scores and picks its blocks, near-ties aside" {
    if (!mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    mlx.installErrorHandler();
    const gpa = testing.allocator;
    var sc = Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    var m: Dsv41Model = undefined;
    m.idx_score_kernel = try buildIdxScoreKernel();
    defer _ = mlx.mlx_fast_metal_kernel_free(m.idx_score_kernel);
    m.idx_tile_kernel = try buildKernel("dsv41_index_tile", &IDX_INS, &.{"scores"}, IDX_TILE_SOURCE, "");
    defer _ = mlx.mlx_fast_metal_kernel_free(m.idx_tile_kernel);
    m.topk_kernel = try buildKernel("dsv41_topk", &.{"x"}, &.{"out"}, TOPK_SOURCE, TOPK_HEADER);
    m.topk_tg = 1024;
    defer _ = mlx.mlx_fast_metal_kernel_free(m.topk_kernel);
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, 5));
    // The release's indexer geometry and the tiny fixture's; keys bf16 and f32; nb off the tile
    // grid, a query that sees one tile only, a start inside a tile.
    for ([_][2]c_int{ .{ 32, 128 }, .{ 8, 32 } }) |g| for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |kdt| for ([_][3]usize{ .{ 9, 5, 0 }, .{ 70, 130, 37 }, .{ 40, 700, 1300 } }) |c| {
        const ih, const ihd = g;
        const L, const nb, const p0 = c;
        const ratio: usize = 2;
        var t: [3]A = undefined;
        for ([_][]const c_int{ &.{ ci(L), ih, ihd }, &.{ ci(nb), ihd }, &.{ ci(L), ih } }, &t, 0..) |sh, *o, i| {
            var r = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_random_normal(&r, sh.ptr, sh.len, if (i == 2) .float32 else kdt, 0, 1, key, sc.s));
            o.* = try sc.keep(r);
        }
        // q as the rope kernel hands it over: rounded to the keys' dtype, widened to f32.
        const q = try sc.astype(t[0], .float32);
        const ws: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(ihd * ih)));
        const want_a = try indexScoresScalar(&sc, &m, q, t[1], t[2], ws, p0, ratio);
        const got_a = try indexScoresTiled(&sc, &m, q, t[1], t[2], ws, p0, ratio);
        // The folded weight scale is the product the indexer used to make first. Not bit for bit:
        // whether the kernel contracts `float(w) * scale * q` into an FMA is the Metal compiler's
        // call per GPU (bit-equal on M5, one rounding apart on the macos-26 CI runner).
        const wb = try sc.astype(t[2], .bfloat16);
        for ([2]bool{ false, true }) |tiled| {
            const f = if (tiled) &indexScoresTiled else &indexScoresScalar;
            const pre = try hostF32(try f(&sc, &m, q, t[1], try sc.mul(try sc.astype(wb, .float32), try sc.f(ws)), 1.0, p0, ratio));
            defer gpa.free(pre);
            const fold = try hostF32(try f(&sc, &m, q, t[1], wb, ws, p0, ratio));
            defer gpa.free(fold);
            for (pre, fold) |a, b| {
                if (std.math.isInf(a)) try testing.expectEqual(a, b) else try testing.expectApproxEqAbs(a, b, 1e-5 * @max(1.0, @abs(a)));
            }
        }
        const want = try hostF32(want_a);
        defer gpa.free(want);
        const got = try hostF32(got_a);
        defer gpa.free(got);
        try testing.expectEqual(L * nb, got.len);
        for (want, got) |w, v| {
            if (std.math.isInf(w)) {
                try testing.expectEqual(w, v);
            } else {
                try testing.expectApproxEqAbs(w, v, 1e-4 * @max(1.0, @abs(w)));
            }
        }
        // Each kernel's picks sit within tolerance of the other's k-th best score: the picks are
        // identical except where the k-th place is a near-tie.
        const sorted = try gpa.alloc(f32, nb);
        defer gpa.free(sorted);
        for ([_]usize{ 4, 512 }) |kk| {
            const k = @min(kk, nb);
            const pw = try hostI32(try topkRows(&sc, &m, want_a, k));
            defer gpa.free(pw);
            const pg = try hostI32(try topkRows(&sc, &m, got_a, k));
            defer gpa.free(pg);
            for ([_][]const f32{ want, got }, [_][]const i32{ pg, pw }) |judge, picks| {
                for (0..L) |l| {
                    @memcpy(sorted, judge[l * nb ..][0..nb]);
                    std.mem.sort(f32, sorted, {}, std.sort.desc(f32));
                    const kth = sorted[k - 1];
                    const tol = 1e-4 * @max(1.0, @abs(kth));
                    for (picks[l * k ..][0..k]) |p| try testing.expect(judge[l * nb + @as(usize, @intCast(p))] >= kth - tol);
                }
            }
        }
    };
}

fn expectTopkValid(judge_row: []const f32, picks_row: []const i32, visible: usize, k: usize, sorted: []f32) !void {
    if (visible == 0) return;
    if (visible <= k) {
        for (0..visible) |v| try testing.expect(std.mem.indexOfScalar(i32, picks_row[0..k], @intCast(v)) != null);
        return;
    }
    @memcpy(sorted[0..visible], judge_row[0..visible]);
    std.mem.sort(f32, sorted[0..visible], {}, std.sort.desc(f32));
    const kth = sorted[k - 1];
    try testing.expect(std.math.isFinite(kth));
    const tol = 1e-4 * @max(1.0, @abs(kth));
    for (picks_row[0..k]) |p| {
        try testing.expect(p >= 0 and @as(usize, @intCast(p)) < visible);
        try testing.expect(judge_row[@intCast(p)] >= kth - tol);
    }
}

fn randIdxInputs(sc: *Scope, key: A, L: usize, nb: usize, ih: usize, ihd: usize, dt: mlx.mlx_dtype, widen_q: bool) !struct { q: A, keys: A, w: A } {
    var t: [3]A = undefined;
    for ([_][]const c_int{ &.{ ci(L), ci(ih), ci(ihd) }, &.{ ci(nb), ci(ihd) }, &.{ ci(L), ci(ih) } }, &t) |sh, *o| {
        var r = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_random_normal(&r, sh.ptr, sh.len, dt, 0, 1, key, sc.s));
        o.* = try sc.keep(r);
    }
    return .{ .q = if (widen_q) try sc.astype(t[0], .float32) else t[0], .keys = t[1], .w = t[2] };
}

fn expectF32Eq(gpa: std.mem.Allocator, want_a: A, got_a: A) !void {
    const want = try hostF32(want_a);
    defer gpa.free(want);
    const got = try hostF32(got_a);
    defer gpa.free(got);
    try testing.expectEqualSlices(f32, want, got);
}

test "dsv41 index_nax: NAX multi-row scorer matches idx_tile scores and top-K picks across shapes, causal edges, and dtypes" {
    // `indexScores` dispatches to the matmul2d scorer only with `MLX_SERVE_DSV41_PF_IDX_NAX` off (on, its scorer first).
    const idx_nax_off = env.override(.MLX_SERVE_DSV41_PF_IDX_NAX, "0");
    defer idx_nax_off.restore();
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    mlx.installErrorHandler();
    const gpa = testing.allocator;
    var sc = Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    var m: Dsv41Model = undefined;
    m.idx_score_kernel = try buildIdxScoreKernel();
    defer _ = mlx.mlx_fast_metal_kernel_free(m.idx_score_kernel);
    m.idx_tile_kernel = try buildKernel("dsv41_index_tile", &IDX_INS, &.{"scores"}, IDX_TILE_SOURCE, "");
    defer _ = mlx.mlx_fast_metal_kernel_free(m.idx_tile_kernel);
    m.idx_nax_kernel = try buildIdxNaxKernel();
    defer _ = mlx.mlx_fast_metal_kernel_free(m.idx_nax_kernel.?);
    m.topk_kernel = try buildKernel("dsv41_topk", &.{"x"}, &.{"out"}, TOPK_SOURCE, TOPK_HEADER);
    m.topk_tg = 1024;
    defer _ = mlx.mlx_fast_metal_kernel_free(m.topk_kernel);

    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, 17));

    const Case = struct { ih: usize, ihd: usize, L: usize, nb: usize, p0: usize, ratio: usize, dt: mlx.mlx_dtype };
    const cases = [_]Case{
        .{ .ih = 32, .ihd = 128, .L = 20, .nb = 5, .p0 = 0, .ratio = 2, .dt = .bfloat16 },
        .{ .ih = 32, .ihd = 128, .L = 17, .nb = 65, .p0 = 1, .ratio = 1, .dt = .bfloat16 },
        .{ .ih = 32, .ihd = 128, .L = 70, .nb = 130, .p0 = 37, .ratio = 2, .dt = .bfloat16 },
        .{ .ih = 32, .ihd = 128, .L = 128, .nb = 4096, .p0 = 0, .ratio = 1, .dt = .bfloat16 },
        .{ .ih = 32, .ihd = 128, .L = 256, .nb = 4099, .p0 = 2000, .ratio = 2, .dt = .bfloat16 },
        .{ .ih = 32, .ihd = 128, .L = 256, .nb = 8192, .p0 = 8192, .ratio = 1, .dt = .bfloat16 },
        .{ .ih = 32, .ihd = 128, .L = 33, .nb = 300, .p0 = 120, .ratio = 2, .dt = .float16 },
        .{ .ih = 8, .ihd = 32, .L = 40, .nb = 700, .p0 = 1300, .ratio = 2, .dt = .bfloat16 },
    };

    for (cases) |cs| {
        const in = try randIdxInputs(&sc, key, cs.L, cs.nb, cs.ih, cs.ihd, cs.dt, true);
        const ws: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cs.ihd * cs.ih)));
        try testing.expect(useIndexNax(&m, sc.s, in.q, in.keys));
        const want_a = try indexScoresTiled(&sc, &m, in.q, in.keys, in.w, ws, cs.p0, cs.ratio);
        const nax_a = try indexScoresNax(&sc, &m, in.q, in.keys, in.w, ws, cs.p0, cs.ratio);
        const via_dispatch_a = try indexScores(&sc, &m, in.q, in.keys, in.w, ws, cs.p0, cs.ratio);
        const want = try hostF32(want_a);
        defer gpa.free(want);
        const direct = try hostF32(nax_a);
        defer gpa.free(direct);
        const via_dispatch = try hostF32(via_dispatch_a);
        defer gpa.free(via_dispatch);
        try testing.expectEqualSlices(f32, direct, via_dispatch);
        try testing.expectEqual(cs.L * cs.nb, direct.len);
        for (want, direct) |w, v| {
            if (std.math.isInf(w)) try testing.expectEqual(w, v) else try testing.expectApproxEqAbs(w, v, 1e-4 * @max(1.0, @abs(w)));
        }
        const sorted = try gpa.alloc(f32, cs.nb);
        defer gpa.free(sorted);
        for ([_]usize{ 4, 512 }) |kk| {
            const k = @min(kk, cs.nb);
            const pw = try hostI32(try topkRows(&sc, &m, want_a, k));
            defer gpa.free(pw);
            const pg = try hostI32(try topkRows(&sc, &m, via_dispatch_a, k));
            defer gpa.free(pg);
            for (0..cs.L) |l| {
                const visible = @min(cs.nb, (cs.p0 + l + 1) / cs.ratio);
                try expectTopkValid(want[l * cs.nb ..][0..cs.nb], pg[l * k ..][0..k], visible, k, sorted);
                try expectTopkValid(direct[l * cs.nb ..][0..cs.nb], pw[l * k ..][0..k], visible, k, sorted);
            }
        }
    }

    // Fallback check: float32 keys, null idx_nax_kernel, and L <= region_rows keep fallback paths clean.
    const fb32 = try randIdxInputs(&sc, key, 20, 100, 32, 128, .float32, false);
    try testing.expect(!useIndexNax(&m, sc.s, fb32.q, fb32.keys));
    try expectF32Eq(gpa, try indexScoresTiled(&sc, &m, fb32.q, fb32.keys, fb32.w, 0.01, 50, 2), try indexScores(&sc, &m, fb32.q, fb32.keys, fb32.w, 0.01, 50, 2));

    const fbb = try randIdxInputs(&sc, key, 20, 100, 32, 128, .bfloat16, false);
    {
        const saved = m.idx_nax_kernel;
        m.idx_nax_kernel = null;
        defer m.idx_nax_kernel = saved;
        try testing.expect(!useIndexNax(&m, sc.s, fbb.q, fbb.keys));
        try expectF32Eq(gpa, try indexScoresTiled(&sc, &m, fbb.q, fbb.keys, fbb.w, 0.01, 50, 2), try indexScores(&sc, &m, fbb.q, fbb.keys, fbb.w, 0.01, 50, 2));
    }

    const fbs = try randIdxInputs(&sc, key, region_rows, 100, 32, 128, .bfloat16, false);
    try testing.expect(!useIndexNax(&m, sc.s, fbs.q, fbs.keys));
    try expectF32Eq(gpa, try indexScoresScalar(&sc, &m, fbs.q, fbs.keys, fbs.w, 0.01, 50, 2), try indexScores(&sc, &m, fbs.q, fbs.keys, fbs.w, 0.01, 50, 2));
}

test "dsv41 decode attention: rows split across threadgroups give the one-threadgroup heads" {
    if (!mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const gpa = testing.allocator;
    var sc = Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    var m: Dsv41Model = undefined;
    m.cfg = .{};
    m.cfg.sliding_window = 128;
    m.act = .bfloat16;
    m.attn_dec_kernel = try buildKernel("dsv41_attn_decode", &ATTN_DEC_INS, &.{"out"}, ATTN_DEC_SOURCE, UNROPE_HEADER);
    defer _ = mlx.mlx_fast_metal_kernel_free(m.attn_dec_kernel);
    m.attn_split_kernel = try buildKernel("dsv41_attn_split", &ATTN_INS, &.{ "pacc", "pm", "pl" }, ATTN_SPLIT_SOURCE, "");
    defer _ = mlx.mlx_fast_metal_kernel_free(m.attn_split_kernel);
    m.attn_merge_kernel = try buildKernel("dsv41_attn_merge", &ATTN_MERGE_INS, &.{"out"}, ATTN_MERGE_SOURCE, UNROPE_HEADER);
    defer _ = mlx.mlx_fast_metal_kernel_free(m.attn_merge_kernel);
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, 4));
    var ly: Layer = undefined;
    var t: [4]A = undefined;
    for ([_][]const c_int{ &.{8}, &.{ 144, 512 }, &.{ 700, 512 }, &.{ 2, 8, 512 } }, &t) |sh, *o| {
        var r = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_random_normal(&r, sh.ptr, sh.len, if (sh.len == 1) .float32 else .bfloat16, 0, 1, key, sc.s));
        o.* = try sc.keep(r);
    }
    ly.sink = t[0];
    const win: Ring = .{ .buf = t[1], .cap = 144, .width = 512 };
    // 300 selected rows, a few of them unset (-1) or past the cache.
    var ids: [2 * 300]i32 = undefined;
    for (&ids, 0..) |*v, i| v.* = if (i % 37 == 5) -1 else if (i % 41 == 7) 900 else @intCast((i * 13) % 700);
    const topk = try sc.ints(&ids, &.{ 2, 300 });
    const one = try hostF32(try attnDecodeSplit(&sc, &m, &ly, t[3], win, t[2], topk, 500, 0.05, 1, null));
    defer gpa.free(one);
    for ([_]c_int{ 2, 4 }) |splits| {
        const got = try hostF32(try attnDecodeSplit(&sc, &m, &ly, t[3], win, t[2], topk, 500, 0.05, splits, null));
        defer gpa.free(got);
        for (got, one) |a, b| try testing.expectApproxEqAbs(b, a, 1e-2 * @max(1.0, @abs(b)));
    }
}

test "dsv41 decode attention: the folded inverse rope is ropeTail of the heads, bit for bit" {
    if (!mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = testing.allocator;
    var sc = Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    var m: Dsv41Model = undefined;
    m.cfg = .{};
    m.cfg.sliding_window = 128;
    m.cfg.dsv4_rope_head_dim = 64;
    m.qat_off = true;
    m.attn_dec_kernel = try buildKernel("dsv41_attn_decode", &ATTN_DEC_INS, &.{"out"}, ATTN_DEC_SOURCE, UNROPE_HEADER);
    defer _ = mlx.mlx_fast_metal_kernel_free(m.attn_dec_kernel);
    m.attn_split_kernel = try buildKernel("dsv41_attn_split", &ATTN_INS, &.{ "pacc", "pm", "pl" }, ATTN_SPLIT_SOURCE, "");
    defer _ = mlx.mlx_fast_metal_kernel_free(m.attn_split_kernel);
    m.attn_merge_kernel = try buildKernel("dsv41_attn_merge", &ATTN_MERGE_INS, &.{"out"}, ATTN_MERGE_SOURCE, UNROPE_HEADER);
    defer _ = mlx.mlx_fast_metal_kernel_free(m.attn_merge_kernel);
    m.rope_kernel = try buildKernel("dsv41_rope_tail", &.{ "x", "periods", "off", "scal" }, &.{"out"}, ROPE_TAIL_SOURCE, FP8_HEADER);
    defer _ = mlx.mlx_fast_metal_kernel_free(m.rope_kernel);
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, 5));
    var per: [32]f32 = undefined;
    for (&per, 0..) |*v, k| v.* = -std.math.pow(f32, 10000, @as(f32, @floatFromInt(k)) / 32);
    const inv = try sc.keep(mlx.mlx_array_new_data(&per, &[_]c_int{32}, 1, .float32));
    var ids: [3 * 300]i32 = undefined;
    for (&ids, 0..) |*v, i| v.* = if (i % 37 == 5) -1 else @intCast((i * 13) % 700);
    const topk = try sc.ints(&ids, &.{ 3, 300 });
    for ([_]mlx.mlx_dtype{ .bfloat16, .float16, .float32 }) |act| {
        m.act = act;
        var ly: Layer = undefined;
        var t: [4]A = undefined;
        for ([_][]const c_int{ &.{8}, &.{ 144, 512 }, &.{ 700, 512 }, &.{ 3, 8, 512 } }, &t) |sh, *o| {
            var r = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_random_normal(&r, sh.ptr, sh.len, if (sh.len == 1) .float32 else act, 0, 1, key, sc.s));
            o.* = try sc.keep(r);
        }
        ly.sink = t[0];
        const win: Ring = .{ .buf = t[1], .cap = 144, .width = 512 };
        // Splits 1 = the one-threadgroup kernel; 2 and 4 = the merge.
        for ([_]c_int{ 1, 2, 4 }) |splits| {
            const p0 = 3001;
            const heads = try attnDecodeSplit(&sc, &m, &ly, t[3], win, t[2], topk, p0, 0.05, splits, null);
            const want = try hostF32(try ropeTail(&sc, &m, heads, inv, try sc.i(p0), 1.0));
            defer gpa.free(want);
            const got = try hostF32(try attnDecodeSplit(&sc, &m, &ly, t[3], win, t[2], topk, p0, 0.05, splits, inv));
            defer gpa.free(got);
            for (got, want) |a, b| try testing.expectEqual(@as(u32, @bitCast(b)), @as(u32, @bitCast(a)));
        }
    }
}

test "dsv41 engram: the kernel writes the op chain's stream bit for bit, decode and prompt widths" {
    if (!mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const gpa = testing.allocator;
    var sc = Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    var m: Dsv41Model = undefined;
    m.cfg = .{};
    m.cfg.dsv4_hc_mult = 4;
    m.engram_kernel = try buildKernel("dsv41_engram", &ENGRAM_INS, &.{"out"}, ENGRAM_SOURCE, "");
    defer _ = mlx.mlx_fast_metal_kernel_free(m.engram_kernel);
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, 7));
    // Each row-reduce width MLX picks (1, 32, 128, 1024 threads); 4 to 32 rows, where its sum switches kernel.
    for ([_]usize{ 64, 128, 1024, 5120 }) |d| for ([_]usize{ 1, 3, 8, 300 }) |L| for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |xdt| {
        m.cfg.hidden_size = @intCast(d);
        m.act = if (xdt == .float32) .float16 else .bfloat16;
        var t: [3]A = undefined;
        for ([_][]const c_int{ &.{ ci(L), 4, ci(d) }, &.{ ci(L), ci(5 * d) }, &.{ 4, ci(d) } }, [_]mlx.mlx_dtype{ xdt, m.act, .float32 }, &t) |sh, dt, *o| {
            var r = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_random_normal(&r, sh.ptr, sh.len, dt, 0, 1, key, sc.s));
            o.* = try sc.keep(r);
        }
        const want = try hostF32(try engramGateOps(&sc, &m, t[2], t[0], t[1]));
        defer gpa.free(want);
        const got = try hostF32(try engramGate(&sc, &m, t[2], t[0], t[1]));
        defer gpa.free(got);
        for (want, got) |a, b| try testing.expectEqual(@as(u32, @bitCast(a)), @as(u32, @bitCast(b)));
    };
}

test "dsv41 ATTN_F16: on NAX the f16 core may serve only where MLX_SERVE_DSV41_ATTN_F16 is named on; without NAX unless =0" {
    for ([_]?[*:0]const u8{ null, "1", "", "0" }, [_]bool{ false, true, true, false }, [_]bool{ true, true, true, false }) |raw, nax, plain| {
        try testing.expectEqual(nax, attnF16At(raw, true));
        try testing.expectEqual(plain, attnF16At(raw, false));
    }
}

test "dsv41 wide attention: the f16 core and the matrix-unit core give the f32 chain's heads at the release's span shape" {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu()) return error.SkipZigTest;
    // Bar: per (row, head) cosine, norm ratio and peak error against the f32 chain, both read in f32.
    const gpa = testing.allocator;
    var sc = Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    var m: Dsv41Model = undefined;
    m.cfg = .{};
    m.cfg.sliding_window = 128;
    m.cfg.dsv4_o_groups = 8;
    m.cfg.dsv4_rope_head_dim = 64;
    m.qat_off = false;
    m.act = .bfloat16;
    m.trace = null;
    m.attn_f16 = false;
    m.attn_softmax_kernel = try buildKernel("dsv41_attn_softmax", &ATTN_SOFTMAX_INS, &.{ "pw", "pc" }, ATTN_SOFTMAX_SOURCE, "");
    defer _ = mlx.mlx_fast_metal_kernel_free(m.attn_softmax_kernel);
    m.rope_kernel = try buildKernel("dsv41_rope_tail", &.{ "x", "periods", "off", "scal" }, &.{"out"}, ROPE_TAIL_SOURCE, FP8_HEADER);
    defer _ = mlx.mlx_fast_metal_kernel_free(m.rope_kernel);
    // The gather's own kernels: a plugin load earlier in the process leaves FLASH_ATTN on.
    const fa_was = fa.ps().*;
    defer fa.ps().* = fa_was;
    fa.ps().* = .{};
    m.attn_gather = if (world.nax()) try GatherAttn.init() else null;
    defer if (m.attn_gather) |*g| g.deinit();
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, 11));
    const Case = struct { L: usize, H: usize, D: usize, wp: usize, nc: usize, K: usize, kw: f32 = 1 };
    for ([_]Case{
        .{ .L = 256, .H = 64, .D = 512, .wp = 127, .nc = 4096, .K = 512 }, // a full span
        .{ .L = 256, .H = 64, .D = 512, .wp = 0, .nc = 0, .K = 0 }, // the first span, window only
        .{ .L = 200, .H = 64, .D = 512, .wp = 40, .nc = 300, .K = 512 }, // a short window, a short last span
        .{ .L = 5, .H = 6, .D = 64, .wp = 3, .nc = 40, .K = 3 }, // odd grids
        .{ .L = 64, .H = 8, .D = 128, .wp = 16, .nc = 200, .K = 16, .kw = 8 }, // keys 8x wider than the norm leaves
    }) |cs| {
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(cs.D)));
        var t: [4]A = undefined;
        // Sink f32; queries 4x wider than the keys so the scaled logits spread like attention's (std ~4).
        const shapes = [_][]const c_int{ &.{ 1, ci(cs.H), 1 }, &.{ ci(cs.L), ci(cs.H), ci(cs.D) }, &.{ ci(cs.wp + cs.L), ci(cs.D) }, &.{ ci(@max(cs.nc, 1)), ci(cs.D) } };
        const widths = [_]f32{ 1, 4, cs.kw, cs.kw };
        for (shapes, widths, &t, 0..) |sh, width, *o, k| {
            var r = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_random_normal(&r, sh.ptr, sh.len, if (k == 0) .float32 else .bfloat16, 0, width, key, sc.s));
            o.* = try sc.keep(r);
        }
        const sink = t[0];
        const q = t[1];
        const keys_w = t[2];
        const comp = if (cs.K > 0) t[3] else none;
        var topk = none;
        if (cs.K > 0) {
            const ids = try gpa.alloc(i32, cs.L * cs.K);
            defer gpa.free(ids);
            for (ids, 0..) |*v, i| v.* = if (i % 37 == 5) -1 else @intCast((i * 13) % cs.nc);
            topk = try sc.ints(ids, &.{ ci(cs.L), ci(cs.K) });
        }
        const band = try windowBand(&sc, cs.wp, cs.L, m.cfg.sliding_window);
        const want = try hostF32(try attnWideF32(&sc, sink, q, keys_w, band, comp, topk, scale, .float32));
        defer gpa.free(want);
        var peak: f64 = 0;
        for (want) |v| peak = @max(peak, @abs(v));
        const gathered = try attnGather(&sc, &m, sink, q, none, keys_w, cs.wp, comp, topk, scale, null);
        if (cs.H == 64 and m.attn_gather != null) try testing.expect(gathered != null);
        // Grouped: the f32 chain's heads through `rope_tail`'s inverse rope, laid out [og, L, H / og * D].
        if (gathered != null) {
            const p0: usize = 1000;
            var per: [32]f32 = undefined;
            for (&per, 0..) |*v, i| v.* = -std.math.pow(f32, 10000, @as(f32, @floatFromInt(i)) / 32);
            const periods = try sc.keep(mlx.mlx_array_new_data(&per, &[_]c_int{32}, 1, .float32));
            const og: usize = 8;
            const got = try hostF32((try attnGather(&sc, &m, sink, q, none, keys_w, cs.wp, comp, topk, scale, .{ .periods = periods, .p0 = p0 })).?);
            defer gpa.free(got);
            const ref_h = try ropeTail(&sc, &m, try attnWideF32(&sc, sink, q, keys_w, band, comp, topk, scale, .float32), periods, try sc.i(@intCast(p0)), 1.0);
            const ref_g = try hostF32(try sc.transpose(try sc.reshape(ref_h, &.{ ci(cs.L), ci(og), ci(cs.H / og * cs.D) }), &.{ 1, 0, 2 }));
            defer gpa.free(ref_g);
            var worst: f64 = 1;
            for (0..og * cs.L * cs.H / og) |r| {
                var dot: f64 = 0;
                var gg: f64 = 0;
                var ww: f64 = 0;
                for (got[r * cs.D ..][0..cs.D], ref_g[r * cs.D ..][0..cs.D]) |a, b| {
                    dot += @as(f64, a) * b;
                    gg += @as(f64, a) * a;
                    ww += @as(f64, b) * b;
                }
                worst = @min(worst, dot / @sqrt(gg * ww));
            }
            std.debug.print("wide attention grouped L={d} K={d}: min cos {d:.7}\n", .{ cs.L, cs.K, worst });
            try testing.expect(worst > 0.9999);
        }
        for ([_]?A{ try attnWide(&sc, &m, sink, q, keys_w, cs.wp, comp, topk, scale, .float32), gathered }, [_][]const u8{ "f16 core", "matrix-unit core" }) |arm, name| {
            const got = try hostF32(arm orelse continue);
            defer gpa.free(got);
            for (got) |v| try testing.expect(std.math.isFinite(v));
            var worst_cos: f64 = 1;
            var worst_ratio: f64 = 1;
            var worst_err: f64 = 0;
            for (0..cs.L * cs.H) |r| {
                const g = got[r * cs.D ..][0..cs.D];
                const w = want[r * cs.D ..][0..cs.D];
                var dot: f64 = 0;
                var gg: f64 = 0;
                var ww: f64 = 0;
                for (g, w) |a, b| {
                    dot += @as(f64, a) * b;
                    gg += @as(f64, a) * a;
                    ww += @as(f64, b) * b;
                    worst_err = @max(worst_err, @abs(@as(f64, a) - b) / peak);
                }
                worst_cos = @min(worst_cos, dot / @sqrt(gg * ww));
                const ratio = @sqrt(gg / ww);
                if (@abs(ratio - 1) > @abs(worst_ratio - 1)) worst_ratio = ratio;
            }
            std.debug.print("wide attention {s} L={d} H={d} K={d}: min cos {d:.7} rms ratio {d:.6} max err/peak {e:.2}\n", .{ name, cs.L, cs.H, cs.K, worst_cos, worst_ratio, worst_err });
            const wide_keys = cs.kw > 1;
            try testing.expect(worst_cos > @as(f64, if (wide_keys) 0.9995 else 0.9999));
            try testing.expect(@abs(worst_ratio - 1) < @as(f64, if (wide_keys) 2e-2 else 5e-3));
            try testing.expect(worst_err < @as(f64, if (wide_keys) 2e-2 else 1e-2));
        }
    }
}

test "dsv41 bench: one-token decode attention as a dependent chain (DSV41_BENCH_ATTN)" {
    if (std.c.getenv("DSV41_BENCH_ATTN") == null) return error.SkipZigTest;
    const gpa = testing.allocator;
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();
    const iou = @import("../../sdk/util/io_util.zig");
    var sc = Scope.init(gpa, s);
    defer sc.deinit();
    var m: Dsv41Model = undefined;
    m.cfg = .{};
    m.cfg.sliding_window = 128;
    m.act = .bfloat16;
    m.attn_dec_kernel = try buildKernel("dsv41_attn_decode", &ATTN_DEC_INS, &.{"out"}, ATTN_DEC_SOURCE, UNROPE_HEADER);
    defer _ = mlx.mlx_fast_metal_kernel_free(m.attn_dec_kernel);
    m.attn_split_kernel = try buildKernel("dsv41_attn_split", &ATTN_INS, &.{ "pacc", "pm", "pl" }, ATTN_SPLIT_SOURCE, "");
    defer _ = mlx.mlx_fast_metal_kernel_free(m.attn_split_kernel);
    m.attn_merge_kernel = try buildKernel("dsv41_attn_merge", &ATTN_MERGE_INS, &.{"out"}, ATTN_MERGE_SOURCE, UNROPE_HEADER);
    defer _ = mlx.mlx_fast_metal_kernel_free(m.attn_merge_kernel);
    var ly: Layer = undefined;
    ly.sink = try sc.zeros(&.{64}, .float32);
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, 9));
    const rnd = struct {
        fn f(sc_: *Scope, key_: A, shape: []const c_int) !A {
            var o = mlx.mlx_array_new();
            return sc_.res(mlx.mlx_random_normal(&o, shape.ptr, shape.len, .bfloat16, 0, 1, key_, sc_.s), &o);
        }
    };
    const win: Ring = .{ .buf = try rnd.f(&sc, key, &.{ 144, 512 }), .cap = 144, .width = 512 };
    for ([_]usize{ 0, 512 }) |k| {
        const nc: usize = 8192;
        const comp = try rnd.f(&sc, key, &.{ @intCast(nc), 512 });
        var ids: [512]i32 = undefined;
        for (&ids, 0..) |*v, i| v.* = @intCast((i * 13) % nc);
        const topk = if (k > 0) try sc.ints(ids[0..k], &.{ 1, @intCast(k) }) else none;
        var q = try rnd.f(&sc, key, &.{ 1, 64, 512 });
        try evalAll(&.{ q, win.buf, comp });
        const steps = 300;
        var best: [2]f64 = .{ std.math.inf(f64), std.math.inf(f64) };
        for (0..3) |_| {
            const t0 = iou.nowUsMonotonic(io);
            for (0..steps) |_| q = try attnDecode(&sc, &m, &ly, q, win, if (k > 0) comp else none, topk, 4096, 0.04, null);
            const t1 = iou.nowUsMonotonic(io);
            try evalAll(&.{q});
            best[0] = @min(best[0], @as(f64, @floatFromInt(t1 - t0)) / steps);
            best[1] = @min(best[1], @as(f64, @floatFromInt(iou.nowUsMonotonic(io) - t1)) / steps);
        }
        std.debug.print("[attn] window 128 + {d} selected rows: build {d:.1} us/call, eval {d:.1} us/call\n", .{ k, best[0], best[1] });
    }
}

test "dsv41 bench: one hyper-connection stage as a dependent chain (DSV41_BENCH_HC = rows)" {
    const rows_s = std.mem.span(std.c.getenv("DSV41_BENCH_HC") orelse return error.SkipZigTest);
    const L: c_int = try std.fmt.parseInt(c_int, rows_s, 10);
    const gpa = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const iou = @import("../../sdk/util/io_util.zig");
    var sc = Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    var m: Dsv41Model = undefined;
    try hcTestModel(&m);
    defer hcTestModelFree(&m);
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, 3));
    var t: [8]A = undefined;
    for ([_][]const c_int{ &.{ L, 4, 5120 }, &.{ 24, 20480 }, &.{24}, &.{24}, &.{5120}, &.{ L, 5120 }, &.{ L, 4 }, &.{ L, 4, 4 } }, &t, 0..) |sh, *o, i| {
        var r = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_random_normal(&r, sh.ptr, sh.len, if (i == 0 or i == 4 or i == 5) .bfloat16 else .float32, 0, if (i == 1) 0.01 else 1, key, sc.s));
        o.* = try sc.keep(r);
    }
    const hc: Hc = .{ .fn_w = t[1], .scale = t[2], .base = t[3] };
    var x = t[0];
    var pre = try onehotPre(&sc, &m, @intCast(L));
    try evalAll(&t);
    var best: f64 = std.math.inf(f64);
    for (0..3) |_| {
        const t0 = iou.nowUsMonotonic(io);
        for (0..200) |_| {
            const r = try hcExpandPreNorm(&sc, &m, x, t[5], &.{ .pre = t[6], .post = t[6], .comb = t[7] }, pre, &hc, t[4]);
            pre = r.sp.pre;
            x = try sc.add(r.x1, try sc.mul(try sc.expand(r.h, 1), try sc.f(1e-3)));
        }
        try evalAll(&.{x});
        best = @min(best, @as(f64, @floatFromInt(iou.nowUsMonotonic(io) - t0)) / 200);
    }
    std.debug.print("[hc] {d} rows: expand+mix+norm+add chain {d:.1} us/call\n", .{ L, best });
}

/// A model with only the hc kernels built, at the release's widths.
fn hcTestModel(m: *Dsv41Model) !void {
    m.cfg = .{};
    m.cfg.hidden_size = 5120;
    m.cfg.dsv4_hc_mult = 4;
    m.cfg.dsv4_hc_sinkhorn_iters = 20;
    m.s = mlx.gpuStream();
    m.act = .bfloat16;
    m.hc_tg = HC_TG;
    m.hc_mix_kernel = try buildKernel("dsv41_hc_mix", &.{ "x", "fn", "scale", "base", "eps" }, &.{"z"}, HC_MIX_SOURCE, "");
    m.hc_norm_kernel = try buildKernel("dsv41_hc_norm", &.{ "z", "x", "cpre", "w", "eps" }, &.{ "pre", "post", "comb", "h_out" }, HC_NORM_SOURCE, "");
    m.hc_stage_kernel = try buildKernel("dsv41_hc_stage", &HC_STAGE_INS, &HC_STAGE_OUTS, HC_STAGE_SOURCE, "");
    m.hc_stage_x_kernel = try buildKernel("dsv41_hc_stage_x", &HC_STAGE_X_INS, &HC_STAGE_X_OUTS, HC_STAGE_X_SOURCE, "");
    m.hc_split_kernel = try buildKernel("dsv41_hc_split", &.{ "z", "eps" }, &.{ "pre", "post", "comb" }, HC_SPLIT_SOURCE, "");
}

fn hcTestModelFree(m: *Dsv41Model) void {
    for ([_]mlx.mlx_fast_metal_kernel{ m.hc_mix_kernel, m.hc_norm_kernel, m.hc_stage_kernel, m.hc_stage_x_kernel, m.hc_split_kernel }) |k| _ = mlx.mlx_fast_metal_kernel_free(k);
}

test "dsv41 state bytes: snapshots bill window, compressed and index capacities until transferred" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const s = mlx.gpuStream();
    const layers = try gpa.alloc(LState, 2);
    defer gpa.free(layers);
    layers[0] = .{ .win = try Ring.init(144, 512, .bfloat16, s) };
    layers[1] = .{ .win = try Ring.init(144, 512, .bfloat16, s), .comp = .{ .width = 512, .dtype = .bfloat16 }, .idx_k = .{ .width = 512, .dtype = .float32 } };
    var st: State = .{ .gpa = gpa, .layers = layers };
    defer for (layers) |*l| l.deinit();
    try testing.expectEqual(@as(u64, 2 * 144 * 512 * 2), stateBytes(&st));
    var row = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(row);
    try mlx.check(mlx.mlx_zeros(&row, &[_]c_int{ 1, 512 }, 2, .bfloat16, s));
    try layers[1].comp.?.append(row, s); // the first append allocates 64 rows of capacity
    try testing.expectEqual(@as(u64, 2 * 144 * 512 * 2 + 64 * 512 * 2), stateBytes(&st));
    try layers[1].idx_k.?.append(row, s);
    const retained_bytes: u64 = 2 * 144 * 512 * 2 + 64 * 512 * 2 + 64 * 512 * 4;
    st.n = 1;
    st.snap_at = 1;
    st.snap_ids = try gpa.dupe(u32, &.{3});
    try snapshotStateIfDue(&st, 1);
    try testing.expectEqual(2 * retained_bytes, stateBytes(&st));
    var sn = st.snap.?;
    st.snap = null;
    defer sn.deinit(gpa);
    try testing.expectEqual(retained_bytes, sn.bytes());
    try testing.expectEqual(retained_bytes, stateBytes(&st));
}

test "dsv41 router: the wide f32 matmul gives the logits the decode kernel gives" {
    if (!mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const gpa = testing.allocator;
    var sc = Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    var m: Dsv41Model = undefined;
    m.gate_kernel = try buildKernel("dsv41_gate", &.{ "x", "w" }, &.{"logits"}, GATE_SOURCE, "");
    defer _ = mlx.mlx_fast_metal_kernel_free(m.gate_kernel);
    const E = 384;
    const D = 5120;
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, 5));
    var xr = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_random_normal(&xr, &[_]c_int{ 40, D }, 2, .bfloat16, 0, 1, key, sc.s));
    const x = try sc.keep(xr);
    var wr = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_random_normal(&wr, &[_]c_int{ E, D }, 2, .bfloat16, 0, 0.02, key, sc.s));
    var ly: Layer = undefined;
    ly.gate_w = try sc.keep(wr);
    const wide = try hostF32(try gateLogits(&sc, &m, &ly, x));
    defer gpa.free(wide);
    var narrow: [E * 8]f32 = undefined;
    var worst: f64 = 0;
    var peak: f64 = 0;
    for (0..5) |blk| {
        const rows = try sc.slice(x, 0, @intCast(blk * 8), @intCast(blk * 8 + 8));
        const got = try hostF32(try gateLogits(&sc, &m, &ly, rows));
        defer gpa.free(got);
        @memcpy(&narrow, got);
        for (narrow, wide[blk * 8 * E ..][0 .. 8 * E]) |a, b| {
            peak = @max(peak, @abs(@as(f64, a)));
            worst = @max(worst, @abs(@as(f64, a) - b));
        }
    }
    try testing.expect(worst / peak < 1e-5);
}

test "dsv41 kv row: a head-width row launches and is normed by its own rms on this GPU" {
    if (!mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const gpa = testing.allocator;
    var sc = Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    var m: Dsv41Model = undefined;
    m.cfg = .{};
    m.cfg.rms_norm_eps = 1e-6;
    m.cfg.dsv4_rope_head_dim = 64;
    m.qat_off = true;
    m.kv_row_kernel = try buildKernel("dsv41_kv_row", &.{ "x", "w", "periods", "off", "eps" }, &.{"out"}, KV_ROW_SOURCE, FP8_HEADER);
    defer _ = mlx.mlx_fast_metal_kernel_free(m.kv_row_kernel);
    const L = 3;
    const D = 512;
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, 11));
    var xr = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_random_normal(&xr, &[_]c_int{ L, D }, 2, .bfloat16, 0, 1, key, sc.s));
    const x = try sc.keep(xr);
    var ly: Layer = undefined;
    ly.kv_norm = try sc.keep(mlx.mlx_array_new_data(&@as([D]f32, @splat(1)), &[_]c_int{D}, 1, .float32));
    ly.kv_norm = try sc.astype(ly.kv_norm, .bfloat16);
    const periods = try sc.keep(mlx.mlx_array_new_data(&@as([32]f32, @splat(1)), &[_]c_int{32}, 1, .float32));
    const got = try hostF32(try kvRow(&sc, &m, &ly, periods, x, try sc.i(0)));
    defer gpa.free(got);
    const xs = try hostF32(x);
    defer gpa.free(xs);
    // Columns before the rope tail are the row times 1/rms.
    for (0..L) |l| {
        var ss: f32 = 0;
        for (xs[l * D ..][0..D]) |v| ss += v * v;
        const inv = 1.0 / @sqrt(ss / D + 1e-6);
        for (0..D - 64) |d| try testing.expectApproxEqAbs(xs[l * D + d] * inv, got[l * D + d], 1e-2 * @max(1.0, @abs(xs[l * D + d] * inv)));
    }
}

test "dsv41 pf kv_rows: MLX_SERVE_DSV41_PF_KV_ROWS's one-simdgroup-a-row kv_row is kv_row's words, QAT on and off, the release width, prompt rows 17 to 17639 at nonzero positions; reversed rope periods fail" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    mlx.installErrorHandler();
    const gpa = testing.allocator;
    var m: Dsv41Model = undefined;
    m.cfg = .{};
    m.cfg.rms_norm_eps = 1e-6;
    m.cfg.dsv4_rope_head_dim = 64;
    m.kv_row_kernel = try buildKernel("dsv41_kv_row", &.{ "x", "w", "periods", "off", "eps" }, &.{"out"}, KV_ROW_SOURCE, FP8_HEADER);
    defer _ = mlx.mlx_fast_metal_kernel_free(m.kv_row_kernel);
    const D = 512;
    const off = env.override(.MLX_SERVE_DSV41_PF_KV_ROWS, "0");
    defer off.restore();
    inline for (.{ false, true }) |qat_off| {
        m.qat_off = qat_off;
        for ([_]usize{ 17, 128, 1254, 4097, 17639 }, 0..) |L, ci_| {
            var sc = Scope.init(gpa, mlx.gpuStream());
            defer sc.deinit();
            var key = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(key);
            try mlx.check(mlx.mlx_random_key(&key, 0x4B5 + ci_));
            var xr = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_random_normal(&xr, &[_]c_int{ ci(L), D }, 2, .bfloat16, 0, 2, key, sc.s));
            const x = try sc.keep(xr);
            var wr = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_random_uniform(&wr, try sc.f(0.5), try sc.f(1.5), &[_]c_int{D}, 1, .bfloat16, key, sc.s));
            var ly: Layer = undefined;
            ly.kv_norm = try sc.keep(wr);
            var pv: [32]f32 = undefined;
            for (&pv, 0..) |*v, i| v.* = std.math.pow(f32, 10000, @as(f32, @floatFromInt(i)) / 32.0);
            const periods = try sc.keep(mlx.mlx_array_new_data(&pv, &[_]c_int{32}, 1, .float32));
            const pos = try sc.i(@intCast(3001 + 7 * ci_));
            const want = try kvRow(&sc, &m, &ly, periods, x, pos);
            const on = env.override(.MLX_SERVE_DSV41_PF_KV_ROWS, "1");
            defer on.restore();
            const before = kv_rows_calls.load(.monotonic);
            const got = try kvRow(&sc, &m, &ly, periods, x, pos);
            const served = kv_rows_calls.load(.monotonic) - before;
            var eq = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(eq);
            try mlx.check(mlx.mlx_array_equal(&eq, want, got, false, sc.s));
            try evalAll(&.{eq});
            var same = false;
            try mlx.check(mlx.mlx_array_item_bool(&same, eq));
            std.debug.print("[kv_rows] QAT {s} rows {d}: served {d}, same words {}\n", .{ if (qat_off) "off" else "on", L, served, same });
            try testing.expectEqual(@as(usize, 1), served);
            try testing.expect(same);
            // Planted: the rope's periods reversed.
            kv_rows_plant = true;
            defer kv_rows_plant = false;
            const bad = try kvRow(&sc, &m, &ly, periods, x, pos);
            var eb = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(eb);
            try mlx.check(mlx.mlx_array_equal(&eb, want, bad, false, sc.s));
            try evalAll(&.{eb});
            var bsame = true;
            try mlx.check(mlx.mlx_array_item_bool(&bsame, eb));
            try testing.expect(!bsame);
        }
    }
}

test "dsv41 hc: a threadgroup the GPU refuses is halved until the kernels launch" {
    if (!mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    mlx.installErrorHandler();
    var m: Dsv41Model = undefined;
    try hcTestModel(&m);
    defer hcTestModelFree(&m);
    m.hc_tg = 4 * HC_TG; // above any Metal cap
    try probeHcThreads(testing.allocator, &m);
    try testing.expect(m.hc_tg >= 32 and m.hc_tg <= HC_TG and m.hc_tg % 32 == 0);
    const granted = m.hc_tg;
    try probeHcThreads(testing.allocator, &m);
    try testing.expectEqual(granted, m.hc_tg);
}

test "dsv41 hc: a decode-width stage gives the wide path's mixes, split, norm and expanded stream bit for bit" {
    if (!mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    mlx.installErrorHandler();
    const gpa = testing.allocator;
    var sc = Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    var m: Dsv41Model = undefined;
    try hcTestModel(&m);
    defer hcTestModelFree(&m);
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, 9));
    try probeHcThreads(gpa, &m);
    // The width the GPU grants and a narrower one: the stage and the wide kernels agree at both.
    const granted = m.hc_tg;
    for ([_]usize{ granted, 256 }) |tg| {
        m.hc_tg = tg;
        for ([_]c_int{ 1, 5, 8, 17, 100, 300, 1027 }) |L| {
            var t: [8]A = undefined;
            for ([_][]const c_int{ &.{ L, 4, 5120 }, &.{ L, 5120 }, &.{ L, 4 }, &.{ L, 4, 4 }, &.{ 24, 20480 }, &.{24}, &.{5120}, &.{ L, 4 } }, &t, 0..) |sh, *o, i| {
                var r = mlx.mlx_array_new();
                const dt: mlx.mlx_dtype = if (i <= 1 or i == 6) .bfloat16 else .float32;
                try mlx.check(mlx.mlx_random_normal(&r, sh.ptr, sh.len, dt, 0, if (i == 4) 0.01 else 1, key, sc.s));
                o.* = try sc.keep(r);
            }
            const hc: Hc = .{ .fn_w = t[4], .scale = t[5], .base = t[5] };
            const sp: Split = .{ .pre = t[2], .post = t[2], .comb = t[3] };
            const cpre = t[7];
            const want_plain = try hcPreNormWide(&sc, &m, t[0], cpre, &hc, t[6]);
            const x1 = try hcExpand(&sc, t[0], t[1], &sp);
            const want_x = try hcPreNormWide(&sc, &m, x1, cpre, &hc, t[6]);
            const got_plain = try hcStage(&sc, &m, t[0], null, cpre, &hc, t[6]);
            const got_x = try hcStage(&sc, &m, t[0], .{ .y = t[1], .sp = &sp }, cpre, &hc, t[6]);
            const pairs = [_][2]A{
                .{ want_plain.h, got_plain.h },     .{ want_plain.sp.pre, got_plain.sp.pre }, .{ want_plain.sp.post, got_plain.sp.post }, .{ want_plain.sp.comb, got_plain.sp.comb },
                .{ x1, got_x.x1 },                  .{ want_x.h, got_x.h },                   .{ want_x.sp.pre, got_x.sp.pre },           .{ want_x.sp.post, got_x.sp.post },
                .{ want_x.sp.comb, got_x.sp.comb },
            };
            for (pairs) |pr| {
                var eq = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(eq);
                try mlx.check(mlx.mlx_array_equal(&eq, pr[0], pr[1], false, sc.s));
                var same = false;
                mlx.check(mlx.mlx_array_eval(eq)) catch |e| {
                    var msg: [512]u8 = undefined;
                    std.debug.print("hc rows={d} tg={d}: {s}\n", .{ L, tg, mlx.takeError(&msg) orelse "no MLX message" });
                    return e;
                };
                try mlx.check(mlx.mlx_array_item_bool(&same, eq));
                try testing.expect(same);
            }
        }
    }
}

test "dsv41 wo_a: fp8 blocks widened to bf16 serve as mxfp8 unchanged, a true bf16 weight stays dense" {
    const s = mlx.gpuStream();
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, 7));
    var r = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(r);
    try mlx.check(mlx.mlx_random_normal(&r, &[_]c_int{ 64, 128 }, 2, .bfloat16, 0, 1, key, s));
    try testing.expect(try exactMxfp8(s, r) == null);
    var qv = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(qv);
    try mlx.check(mlx.mlx_quantize(&qv, r, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "mxfp8", none, s));
    var q0 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q0);
    var s0 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(s0);
    try mlx.check(mlx.mlx_vector_array_get(&q0, qv, 0));
    try mlx.check(mlx.mlx_vector_array_get(&s0, qv, 1));
    var wide = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wide);
    try mlx.check(mlx.mlx_dequantize(&wide, q0, s0, none, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "mxfp8", none, .{ .value = .bfloat16, .has_value = true }, s));
    const pair = (try exactMxfp8(s, wide)).?;
    defer for (pair) |x| {
        _ = mlx.mlx_array_free(x);
    };
    var back = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(back);
    try mlx.check(mlx.mlx_dequantize(&back, pair[0], pair[1], none, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "mxfp8", none, .{ .value = .bfloat16, .has_value = true }, s));
    var eq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(eq);
    try mlx.check(mlx.mlx_array_equal(&eq, back, wide, false, s));
    var same = false;
    try mlx.check(mlx.mlx_array_eval(eq));
    try mlx.check(mlx.mlx_array_item_bool(&same, eq));
    try testing.expect(same);
}

test "dsv41 prefill: chunk time against depth (DSV41_PREFILL)" {
    // DSV41_PREFILL = a pack dir; DSV41_PREFILL_CTX prompt tokens (default 131072) in DSV41_PREFILL_CHUNK-row chunks
    // (default 8192), the buffer cache released after each as the engine's prefill does; DSV41_PREFILL_MOE_ROWS the
    // rows one MoE call takes (default `MOE_ROWS`).
    const dir = std.mem.span(std.c.getenv("DSV41_PREFILL") orelse return error.SkipZigTest);
    const ctx = if (std.c.getenv("DSV41_PREFILL_CTX")) |v| try std.fmt.parseInt(usize, std.mem.span(v), 10) else 131072;
    const chunk = if (std.c.getenv("DSV41_PREFILL_CHUNK")) |v| try std.fmt.parseInt(usize, std.mem.span(v), 10) else 8192;
    const gpa = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const cfg = try testConfig(io, dir);
    var w = try loadPack(io, gpa, dir, false);
    defer w.deinit();
    const m = try init(gpa, &cfg, &w, mlx.gpuStream(), .{ .pack_dir = dir, .head_8bit = true, .dspark = std.c.getenv("DSV41_PREFILL_DSPARK") != null });
    defer m.deinit();
    if (std.c.getenv("DSV41_PREFILL_MOE_ROWS")) |v| m.moe_rows = try std.fmt.parseInt(usize, std.mem.span(v), 10);
    // As the server runs after a load: the 8 GB buffer-pool cap and the weights wired resident.
    @import("../../mlx/state.zig").applyMlxCacheLimit();
    const wired = mlx.applyWiredPolicy();
    var live: usize = 0;
    _ = mlx.mlx_get_active_memory(&live);
    std.debug.print("[dsv41-prefill] wired {s} {d} MB, resident {d} MB\n", .{ @tagName(wired.mode), (wired.target orelse 0) >> 20, live >> 20 });
    const prompt = try gpa.alloc(u32, ctx);
    defer gpa.free(prompt);
    for (prompt, 0..) |*t, k| t.* = @intCast((k * 7919 + 13) % @min(m.vocab, 100000));
    if (std.c.getenv("DSV41_PREFILL_TEXT")) |tp| { // real text, cycled to the context: Engram reads repeat as prose does
        var tok = try @import("../../sdk/tokenizer/tokenizer.zig").loadTokenizer(io, gpa, dir);
        defer tok.deinit();
        const text = try std.Io.Dir.cwd().readFileAlloc(io, std.mem.span(tp), gpa, .limited(64 << 20));
        defer gpa.free(text);
        const ids = try tok.encode(gpa, text[0..@min(text.len, ctx * 8)]);
        defer gpa.free(ids);
        for (prompt, 0..) |*t, k| t.* = ids[k % ids.len];
    }
    // As `armPrompt` does for a served prompt: Engram reads each next chunk behind the running one.
    // DSV41_PREFILL_SERVED runs the server's own path: the armed prompt with its captures, `extendResumable`.
    const served = std.c.getenv("DSV41_PREFILL_SERVED") != null;
    if (served) {
        try reset(m, gpa);
        try armPrompt(m, prompt, null, true);
    } else m.prompt = try m.gpa.dupe(u32, prompt);
    var st = try initState(m, gpa);
    defer st.deinit();
    const t_all = monoUs();
    var window_us: i64 = 0;
    var n_window: usize = 0;
    var at: usize = 0;
    var base: usize = 0;
    var transient: usize = 0;
    while (at < ctx) : (at += chunk) {
        const t0 = monoUs();
        _ = mlx.mlx_get_active_memory(&base);
        _ = mlx.mlx_reset_peak_memory();
        const piece = prompt[at..@min(ctx, at + chunk)];
        const l = if (served) try extendResumable(m, gpa, piece, null) else try extend(m, gpa, &st, piece, .last);
        try mlx.check(mlx.mlx_array_eval(l));
        _ = mlx.mlx_array_free(l);
        var peak: usize = 0;
        _ = mlx.mlx_get_peak_memory(&peak);
        transient = @max(transient, peak -| base);
        _ = mlx.mlx_clear_cache();
        window_us += monoUs() - t0;
        n_window += 1;
        if (n_window * chunk >= 16384 or at + chunk >= ctx) {
            std.debug.print("[dsv41-prefill] depth {d}k: {d:.1} ms/chunk\n", .{ (at + chunk) / 1024, @as(f64, @floatFromInt(window_us)) / 1000.0 / @as(f64, @floatFromInt(n_window)) });
            window_us = 0;
            n_window = 0;
        }
    }
    std.debug.print("[dsv41-prefill] chunk {d}: {d} tokens in {d:.2} s, peak transient {d} MB, bill {d} MB\n", .{ chunk, ctx, @as(f64, @floatFromInt(monoUs() - t_all)) / 1e6, transient >> 20, prefillBytes(&m.cfg, 0, ctx, chunk, 0) >> 20 });
}

/// One arm of the pass-plan test: the served path over `prompt` (armed as the server arms it), its rows but the last
/// in the passes `cuts` (`[from, to)` into the prompt), then the last row: that row's logits, every layer's state at the
/// prompt's end as the next step reads it (the window ring's rows for the last `sliding_window` positions, the compressed
/// and indexer rows), named by layer, the position reached, and the greedy tokens after.
const PassArm = struct {
    logits: []f32,
    arrays: []A,
    names: [][24]u8,
    n: usize,
    /// The greedy tokens after the prompt (`DSV41_PASS_EQ_GREEDY`, default 4).
    tokens: []u32,
    ms: i64,

    fn deinit(a: *PassArm) void {
        testing.allocator.free(a.logits);
        for (a.arrays) |x| _ = mlx.mlx_array_free(x);
        testing.allocator.free(a.arrays);
        testing.allocator.free(a.names);
        testing.allocator.free(a.tokens);
    }
};

fn argmaxOf(row: []const f32) u32 {
    var b: usize = 0;
    for (row, 0..) |v, k| {
        if (v > row[b]) b = k;
    }
    return @intCast(b);
}

fn passArm(m: *Dsv41Model, prompt: []const u32, cuts: []const [2]usize, greedy: usize) !PassArm {
    const gpa = testing.allocator;
    try reset(m, gpa);
    try armPrompt(m, prompt, null, true);
    const t0 = monoUs();
    for (cuts) |c| {
        const l = try extendResumable(m, gpa, prompt[c[0]..c[1]], null);
        try mlx.check(mlx.mlx_array_eval(l));
        _ = mlx.mlx_array_free(l);
        _ = mlx.mlx_clear_cache();
    }
    const last = try extendResumable(m, gpa, prompt[prompt.len - 1 ..], null);
    defer _ = mlx.mlx_array_free(last);
    const logits = try hostF32(last);
    errdefer gpa.free(logits);
    const ms = @divTrunc(monoUs() - t0, 1000);
    const st = &m.dec_state.?;
    var xs: std.ArrayList(A) = .empty;
    errdefer {
        for (xs.items) |x| _ = mlx.mlx_array_free(x);
        xs.deinit(gpa);
    }
    var names: std.ArrayList([24]u8) = .empty;
    errdefer names.deinit(gpa);
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    const w = @min(m.cfg.sliding_window, st.n);
    for (st.layers, 0..) |*l, li| {
        var nm: [24]u8 = @splat(0);
        try xs.append(gpa, sc.out(try l.win.read(&sc, st.n - w, st.n)));
        try names.append(gpa, nm);
        _ = try std.fmt.bufPrint(&names.items[names.items.len - 1], "layer {d} window", .{li});
        if (l.comp) |*r| if (r.used > 0) {
            try xs.append(gpa, try r.view(r.used, m.s));
            nm = @splat(0);
            _ = try std.fmt.bufPrint(&nm, "layer {d} compressed", .{li});
            try names.append(gpa, nm);
        };
        if (l.idx_k) |*r| if (r.used > 0) {
            try xs.append(gpa, try r.view(r.used, m.s));
            nm = @splat(0);
            _ = try std.fmt.bufPrint(&nm, "layer {d} index keys", .{li});
            try names.append(gpa, nm);
        };
    }
    try evalAll(xs.items);
    const out: PassArm = .{ .logits = logits, .arrays = try xs.toOwnedSlice(gpa), .names = try names.toOwnedSlice(gpa), .n = st.n, .tokens = try gpa.alloc(u32, greedy), .ms = ms };
    var tok = argmaxOf(logits);
    errdefer gpa.free(out.tokens);
    for (out.tokens) |*t| {
        t.* = tok;
        const l = try extendResumable(m, gpa, &.{tok}, null);
        defer _ = mlx.mlx_array_free(l);
        const row = try hostF32(l);
        defer gpa.free(row);
        tok = argmaxOf(row);
    }
    return out;
}

/// How many of `want`'s greedy tokens `got` repeats before the first that differs, in words.
fn greedyAgree(buf: []u8, want: *const PassArm, got: *const PassArm) ![]const u8 {
    const n = @min(want.tokens.len, got.tokens.len);
    for (want.tokens[0..n], got.tokens[0..n], 0..) |a, b, k| {
        if (a != b) return std.fmt.bufPrint(buf, "first divergent token at {d} of {d} ({d} vs {d})", .{ k, n, b, a });
    }
    return std.fmt.bufPrint(buf, "all {d} tokens agree", .{n});
}

/// How far `got` is from `want`: each state array's l2 distance over its norm (`state`, caller frees), and the next
/// token's logits as 1 - cosine. Null where the position or the arrays' shapes differ.
const PassDist = struct { state: []f32, logits: f64 };

fn passDist(want: *const PassArm, got: *const PassArm) !?PassDist {
    if (got.n != want.n or got.arrays.len != want.arrays.len) return null;
    const out = try testing.allocator.alloc(f32, want.arrays.len);
    errdefer testing.allocator.free(out);
    for (want.arrays, got.arrays, out) |w, g, *e| {
        if (!std.mem.eql(c_int, mlx.getShape(w), mlx.getShape(g))) {
            testing.allocator.free(out);
            return null;
        }
        var sc = Scope.init(testing.allocator, mlx.gpuStream());
        defer sc.deinit();
        const wf = try sc.astype(w, .float32);
        const d = try sc.sub(try sc.astype(g, .float32), wf);
        var o1 = mlx.mlx_array_new();
        const dd = try sc.res(mlx.mlx_sum(&o1, try sc.mul(d, d), false, sc.s), &o1);
        var o2 = mlx.mlx_array_new();
        const ww = try sc.res(mlx.mlx_sum(&o2, try sc.mul(wf, wf), false, sc.s), &o2);
        try evalAll(&.{ dd, ww });
        var vd: f32 = 0;
        var vw: f32 = 0;
        try mlx.check(mlx.mlx_array_item_float32(&vd, dd));
        try mlx.check(mlx.mlx_array_item_float32(&vw, ww));
        e.* = if (vw > 0) @sqrt(vd / vw) else if (vd > 0) std.math.inf(f32) else 0;
    }
    var dot: f64 = 0;
    var gg: f64 = 0;
    var wsq: f64 = 0;
    for (got.logits, want.logits) |a, b| {
        dot += @as(f64, a) * b;
        gg += @as(f64, a) * a;
        wsq += @as(f64, b) * b;
    }
    return .{ .state = out, .logits = 1 - dot / @sqrt(gg * wsq) };
}

/// `got` against the default plan `want`, held to `spread`, the default plan's own spread across its cuts: every state
/// array within twice its spread plus 1%, the logits' 1 - cosine within twice the spread plus 1e-3. Printed either way,
/// the worst array named, and (`profile`) every array's distance.
fn passClose(label: []const u8, want: *const PassArm, got: *const PassArm, spread: *const PassDist, profile: bool) !bool {
    var lb_g: [96]u8 = undefined;
    std.debug.print("[dsv41-pass] {s}: {d} ms, position {d} (want {d}), greedy {s}\n", .{ label, got.ms, got.n, want.n, try greedyAgree(&lb_g, want, got) });
    const dist = (try passDist(want, got)) orelse {
        std.debug.print("[dsv41-pass] {s}: the position or the state's shapes differ\n", .{label});
        return false;
    };
    defer testing.allocator.free(dist.state);
    var ok = true;
    var worst: usize = 0;
    var worst_r: f32 = 0;
    var over: usize = 0;
    for (dist.state, spread.state, 0..) |e, r, k| {
        const bound = 2 * r + 1e-2;
        if (!(e <= bound)) {
            ok = false;
            over += 1;
        }
        if (e / bound > worst_r) {
            worst_r = e / bound;
            worst = k;
        }
    }
    const lb = 2 * spread.logits + 1e-3;
    if (!(dist.logits <= lb)) ok = false;
    if (profile) for (dist.state, spread.state, 0..) |e, r, k| std.debug.print("[dsv41-pass] {s}: {s} l2 {e:.3} (spread {e:.3})\n", .{ label, std.mem.sliceTo(&want.names[k], 0), e, r });
    std.debug.print("[dsv41-pass] {s}: state {d} of {d} arrays past their bound, worst {s} l2 {e:.3} (default plan's own spread {e:.3}); logits 1-cos {e:.3} (bound {e:.3}) -> {s}\n", .{ label, over, dist.state.len, std.mem.sliceTo(&want.names[worst], 0), dist.state[worst], spread.state[worst], dist.logits, lb, if (ok) "within" else "OUT" });
    return ok;
}

test "dsv41 pass size: on a real pack the pass plan's prefill (near-equal passes, one MoE call each, no lead) is within the default plan's own spread across its cuts, one pass or two, and dropping the lead moves no word; a planted cut that repeats a boundary row fails (DSV41_PASS_EQ)" {
    // DSV41_PASS_EQ = a pack dir; DSV41_PASS_EQ_CTX prompt tokens (default 17639; 0 with DSV41_PASS_EQ_TEXT: the text's
    // own tokens); DSV41_PASS_EQ_TEXT a text file whose tokens, cycled, make the prompt (default: a fixed id walk);
    // DSV41_PASS_EQ_GREEDY the greedy tokens each arm runs after the prompt (default 4).
    const dir = std.mem.span(std.c.getenv("DSV41_PASS_EQ") orelse return error.SkipZigTest);
    const ctx_env: ?usize = if (std.c.getenv("DSV41_PASS_EQ_CTX")) |v| try std.fmt.parseInt(usize, std.mem.span(v), 10) else null;
    const greedy: usize = if (std.c.getenv("DSV41_PASS_EQ_GREEDY")) |v| try std.fmt.parseInt(usize, std.mem.span(v), 10) else 4;
    const gpa = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const cfg = try testConfig(io, dir);
    var w = try loadPack(io, gpa, dir, false);
    defer w.deinit();
    const was = env.override(.MLX_SERVE_DSV41_PF_PASS_SIZE, "1");
    const m = init(gpa, &cfg, &w, mlx.gpuStream(), .{ .pack_dir = dir, .head_8bit = true, .dspark = false }) catch |e| {
        was.restore();
        return e;
    };
    defer m.deinit();
    was.restore();
    @import("../../mlx/state.zig").applyMlxCacheLimit();
    _ = mlx.applyWiredPolicy();
    // The switch engaged at load: one MoE call a pass, and (the tables held on a box that holds them) no lead.
    var held = m.engrams.len > 0;
    for (m.engrams) |*e| held = held and e.table.isHeld();
    std.debug.print("[dsv41-pass] switch: plan {} moe_rows {d} no_lead {} (tables held {})\n", .{ m.pass_plan, m.moe_rows, m.pass_no_lead, held });
    try testing.expect(m.pass_plan and m.moe_rows == PASS_MOE_ROWS and m.pass_no_lead == held);
    var text_ids: []const u32 = &.{};
    defer gpa.free(text_ids);
    if (std.c.getenv("DSV41_PASS_EQ_TEXT")) |tp| {
        var tok = try @import("../../sdk/tokenizer/tokenizer.zig").loadTokenizer(io, gpa, dir);
        defer tok.deinit();
        const text = try std.Io.Dir.cwd().readFileAlloc(io, std.mem.span(tp), gpa, .limited(64 << 20));
        defer gpa.free(text);
        const cap = ctx_env orelse 17639;
        text_ids = try tok.encode(gpa, if (cap == 0) text else text[0..@min(text.len, cap * 8)]);
    }
    const want_ctx = ctx_env orelse 17639;
    const ctx = if (want_ctx == 0 and text_ids.len > 0) text_ids.len else if (want_ctx == 0) 17639 else want_ctx;
    const prompt = try gpa.alloc(u32, ctx);
    defer gpa.free(prompt);
    for (prompt, 0..) |*t, k| t.* = if (text_ids.len > 0) text_ids[k % text_ids.len] else @intCast((k * 7919 + 13) % @min(m.vocab, 100000));
    std.debug.print("[dsv41-pass] prompt: {d} tokens{s}, {d} greedy tokens an arm\n", .{ ctx, if (text_ids.len > 0) " of text" else " (id walk)", greedy });
    const rows = ctx - 1;
    var cuts: std.ArrayList([2]usize) = .empty;
    defer cuts.deinit(gpa);
    const Plan = struct {
        fn of(list: *std.ArrayList([2]usize), n: usize, chunk: usize) ![]const [2]usize {
            list.clearRetainingCapacity();
            var at: usize = 0;
            while (at < n) : (at += chunk) try list.append(testing.allocator, .{ at, @min(n, at + chunk) });
            return list.items;
        }
    };

    // The default plan: the engine's chunks, the MoE at `MOE_ROWS`, the lead as today. Every row-wise stage gives a row
    // the same words whatever rows share its launch, but the router under 1,707 rows (MLX's split-K matmul,
    // prompt/m_invariance_test.zig): at 8192 the served cut's last chunk (17,638 rows: 1,254) routes on it. So the
    // default plan's own spread is its 8192-row cut against a cut whose every chunk is 1,707 rows or more, and the pass
    // plan must be that cut's bits.
    m.moe_rows = MOE_ROWS;
    m.pass_no_lead = false;
    // A first prompt compiles the launches and fills the buffer cache: timed apart, not compared.
    var warm = try passArm(m, prompt, try Plan.of(&cuts, rows, 8192), greedy);
    std.debug.print("[dsv41-pass] warm-up (default plan): {d} ms\n", .{warm.ms});
    warm.deinit();
    var want = try passArm(m, prompt, try Plan.of(&cuts, rows, 8192), greedy);
    defer want.deinit();
    const wide_cut = wide: {
        var w8: usize = 8192;
        while (w8 > 1707 and rows % w8 != 0 and rows % w8 < 1707) w8 -= SPAN;
        break :wide w8;
    };
    var alt = try passArm(m, prompt, try Plan.of(&cuts, rows, wide_cut), greedy);
    defer alt.deinit();
    const alt_cuts = cuts.items.len;
    const own = (try passDist(&want, &alt)) orelse return error.TestUnexpectedResult;
    defer gpa.free(own.state);
    var lb_alt: [96]u8 = undefined;
    var rw: usize = 0;
    for (own.state, 0..) |e, k| {
        if (e > own.state[rw]) rw = k;
    }
    std.debug.print("[dsv41-pass] default plan at 8192: {d} ms, {d} state arrays, greedy {any}; at {d} ({d} chunks, none under 1,707 rows): {d} ms, greedy {s}, worst {s} l2 {e:.3}, logits 1-cos {e:.3}\n", .{ want.ms, want.arrays.len, want.tokens, wide_cut, alt_cuts, alt.ms, try greedyAgree(&lb_alt, &want, &alt), std.mem.sliceTo(&want.names[rw], 0), own.state[rw], own.logits });
    m.moe_rows = PASS_MOE_ROWS;
    m.pass_no_lead = held;
    var ok = true;
    // One pass of every row, then two near-equal passes (`passRows` at half the rows).
    for ([_]usize{ rows, (rows + 1) / 2 }, 0..) |max, k| {
        var got = try passArm(m, prompt, try Plan.of(&cuts, rows, passRows(rows, max)), greedy);
        defer got.deinit();
        var lb: [64]u8 = undefined;
        const label = try std.fmt.bufPrint(&lb, "{d} pass(es) of {d}", .{ cuts.items.len, passRows(rows, max) });
        std.debug.print("[dsv41-pass] {s}: the default plan's bits at {d}: {}\n", .{ label, wide_cut, try passSame(&alt, &got) });
        if (!try passClose(label, &want, &got, &own, k == 0)) ok = false;
    }
    // Dropping the lead moves no word: the cut with no lead is its bits with the lead. Printed, not held: the one pass
    // with its MoE in that cut's calls against that cut (a launch past 8192 rows rounds some stage in another order).
    {
        m.moe_rows = MOE_ROWS;
        defer m.moe_rows = PASS_MOE_ROWS;
        var d2 = try passArm(m, prompt, try Plan.of(&cuts, rows, wide_cut), greedy);
        defer d2.deinit();
        const same = try passSame(&alt, &d2);
        std.debug.print("[dsv41-pass] the {d} cut with no lead, the MoE at 8192: its bits with the lead: {}\n", .{ wide_cut, same });
        if (!same) ok = false;
        m.moe_rows = wide_cut;
        var d1 = try passArm(m, prompt, try Plan.of(&cuts, rows, rows), greedy);
        defer d1.deinit();
        std.debug.print("[dsv41-pass] one pass, the MoE in {d}-row calls: the default plan's bits at {d}: {}\n", .{ wide_cut, wide_cut, try passSame(&alt, &d1) });
    }
    // Planted: the two passes, the second starting one row early (its first row the first pass's last again) and
    // ending one row early, so the position reached is the same.
    const c = passRows(rows, (rows + 1) / 2);
    const planted = [_][2]usize{ .{ 0, c }, .{ c - 1, rows - 1 } };
    var bad = try passArm(m, prompt, &planted, greedy);
    defer bad.deinit();
    try testing.expect(!try passSame(&alt, &bad));
    try testing.expect(!try passClose("planted: a boundary row repeated", &want, &bad, &own, false));
    try testing.expect(ok);
}

/// Whether `got` is `want` bit for bit: the position, every state array's words and the next token's logits.
fn passSame(want: *const PassArm, got: *const PassArm) !bool {
    if (got.n != want.n or got.arrays.len != want.arrays.len) return false;
    if (!std.mem.eql(u8, std.mem.sliceAsBytes(want.logits), std.mem.sliceAsBytes(got.logits))) return false;
    for (want.arrays, got.arrays) |w, g| {
        if (!std.mem.eql(c_int, mlx.getShape(w), mlx.getShape(g))) return false;
        var eq = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(eq);
        try mlx.check(mlx.mlx_array_equal(&eq, w, g, false, mlx.gpuStream()));
        try mlx.check(mlx.mlx_array_eval(eq));
        var v: bool = false;
        try mlx.check(mlx.mlx_array_item_bool(&v, eq));
        if (!v) return false;
    }
    return true;
}

test "dsv41 engram gpu ids: steps whose token stays on the GPU decode as with the host hash, the history the same, the switch engaged (DSV41_STEP pack)" {
    const dir = std.mem.span(std.c.getenv("DSV41_STEP") orelse return error.SkipZigTest);
    const gpa = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var ov = env.override(.MLX_SERVE_DSV41_ENGRAM_GPU_IDS, "1");
    defer ov.restore();
    const cfg = try testConfig(io, dir);
    var w = try loadPack(io, gpa, dir, false);
    defer w.deinit();
    const m = try init(gpa, &cfg, &w, mlx.gpuStream(), .{ .pack_dir = dir, .head_8bit = true });
    defer m.deinit();
    try testing.expect(m.engram_ids != null);
    const prompt = try gpa.alloc(u32, 1024);
    defer gpa.free(prompt);
    for (prompt, 0..) |*t, k| t.* = @intCast((k * 7919 + 13) % @min(m.vocab, 100000));
    // Two states on one model: [0] hashes on the host (the switch's constants set aside for its steps), [1] on the GPU.
    var st: [2]State = .{ try initState(m, gpa), try initState(m, gpa) };
    defer for (&st) |*x| x.deinit();
    var l: [2]A = undefined;
    for (&st, &l) |*x, *o| o.* = try extend(m, gpa, x, prompt, .last);
    defer for (l) |o| {
        _ = mlx.mlx_array_free(o);
    };
    const ctx = m.engram_ids;
    defer m.engram_ids = ctx;
    var worst: f64 = 0;
    for (0..16) |_| {
        const tok = try argmaxHost(l[0]);
        for (&st, &l, 0..) |*x, *o, k| {
            const g = mlx.mlx_array_new_data(&tok, &[_]c_int{1}, 1, .uint32);
            defer _ = mlx.mlx_array_free(g);
            m.engram_ids = if (k == 1) ctx else null;
            const n = try extendIds(m, gpa, x, .{ .gpu = g }, .last, null);
            _ = mlx.mlx_array_free(o.*);
            o.* = n;
        }
        const a = try hostF32(l[0]);
        defer gpa.free(a);
        const b = try hostF32(l[1]);
        defer gpa.free(b);
        worst = @max(worst, dkern.relRms(b, a));
    }
    std.debug.print("[engram-ids] 16 steps after a 1024-token prompt: logits rel rms vs the host hash, worst {e:.2}; history {s}\n", .{ worst, if (std.mem.eql(u32, st[0].hist.items, st[1].hist.items)) "equal" else "DIFFERS" });
    try testing.expectEqualSlices(u32, st[0].hist.items, st[1].hist.items);
    // The one-launch wkv sums in another order than the host rows' chain: a reordering's distance, not a token's.
    try testing.expect(worst < 5e-2);
    try testing.expect(m.dec.engaged & (1 << 6) != 0);
}

test "dsv41 engram kv cache: GPU-id steps through the cache decode as the slot kernel without it bit for bit, the cache hitting, the switches engaged (DSV41_STEP pack)" {
    const dir = std.mem.span(std.c.getenv("DSV41_STEP") orelse return error.SkipZigTest);
    const gpa = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var ov = env.override(.MLX_SERVE_DSV41_ENGRAM_GPU_IDS, "1");
    defer ov.restore();
    var ov_s = env.override(.MLX_SERVE_DSV41_ENGRAM_KV_SLOTS, "1");
    defer ov_s.restore();
    var ov_c = env.override(.MLX_SERVE_DSV41_ENGRAM_KV_CACHE, "1");
    defer ov_c.restore();
    const cfg = try testConfig(io, dir);
    var w = try loadPack(io, gpa, dir, false);
    defer w.deinit();
    const m = try init(gpa, &cfg, &w, mlx.gpuStream(), .{ .pack_dir = dir, .head_8bit = true });
    defer m.deinit();
    try testing.expect(m.engram_ids != null and m.kvc != null);
    const prompt = try gpa.alloc(u32, 1024);
    defer gpa.free(prompt);
    // A prompt of one 37-token phrase over and over: greedy decode goes on repeating it, so its n-grams come back.
    for (prompt, 0..) |*t, k| t.* = @intCast(((k % 37) * 7919 + 13) % @min(m.vocab, 100000));
    // [0] steps without the cache (set aside for its steps), [1] through it; a third state between [1]'s steps
    // empties it once (the owner changes), and [1] refills it.
    var st: [3]State = .{ try initState(m, gpa), try initState(m, gpa), try initState(m, gpa) };
    defer for (&st) |*x| x.deinit();
    var l: [3]A = undefined;
    for (&st, &l) |*x, *o| o.* = try extend(m, gpa, x, prompt[0 .. 1024 - 64 * @as(usize, @intFromBool(x == &st[2]))], .last);
    defer for (l) |o| {
        _ = mlx.mlx_array_free(o);
    };
    var nh: usize = 0;
    var differ: usize = 0;
    const steps = 96;
    for (0..steps) |i| {
        const tok = try argmaxHost(l[0]);
        for (0..3) |k| {
            if (k == 2 and i != steps / 2) continue;
            const g = mlx.mlx_array_new_data(&tok, &[_]c_int{1}, 1, .uint32);
            defer _ = mlx.mlx_array_free(g);
            // The cache moved out for [0]'s step and back after it.
            const held = if (k == 0) m.kvc else null;
            if (k == 0) m.kvc = null;
            defer if (k == 0) {
                m.kvc = held;
            };
            const n = try extendIds(m, gpa, &st[k], .{ .gpu = g }, .last, null);
            _ = mlx.mlx_array_free(l[k]);
            l[k] = n;
            if (k == 1) nh += try dkern.engram_kvc.hits(m.kvc.?.last);
        }
        const a = try hostF32(l[0]);
        defer gpa.free(a);
        const b = try hostF32(l[1]);
        defer gpa.free(b);
        differ += @intFromBool(!std.mem.eql(u8, std.mem.sliceAsBytes(a), std.mem.sliceAsBytes(b)));
    }
    const slots = steps * m.kvc.?.nt;
    std.debug.print("[engram-kvc] {d} steps after a 1024-token prompt: {d} of {d} slot partials read from the cache; logits differ from the uncached slot kernel's in {d} steps\n", .{ steps, nh, slots, differ });
    try testing.expectEqual(@as(usize, 0), differ);
    try testing.expect(nh > 0);
    try testing.expect(m.dec.engaged & (1 << 7) != 0);
}

test "dsv41 decode step: serial one-token steps as the server pipelines them (DSV41_STEP)" {
    // DSV41_STEP = a pack dir; DSV41_STEP_CTX prompt tokens first (default 1024).
    const dir = std.mem.span(std.c.getenv("DSV41_STEP") orelse return error.SkipZigTest);
    const ctx = if (std.c.getenv("DSV41_STEP_CTX")) |v| try std.fmt.parseInt(usize, std.mem.span(v), 10) else 1024;
    const gpa = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const cfg = try testConfig(io, dir);
    var w = try loadPack(io, gpa, dir, false);
    defer w.deinit();
    const m = try init(gpa, &cfg, &w, mlx.gpuStream(), .{ .pack_dir = dir, .head_8bit = true });
    defer m.deinit();
    const prompt = try gpa.alloc(u32, ctx);
    defer gpa.free(prompt);
    for (prompt, 0..) |*t, k| t.* = @intCast((k * 7919 + 13) % @min(m.vocab, 100000));
    var st = try initState(m, gpa);
    defer st.deinit();
    const tok: u32 = blk: {
        const l = try meterPrefill(m, gpa, &st, prompt);
        defer _ = mlx.mlx_array_free(l);
        break :blk try argmaxHost(l);
    };
    const n = 256;
    const warm = 64; // the first steps only time the host queueing ahead of the GPU
    const iou = @import("../../sdk/util/io_util.zig");
    var total: [n]i64 = undefined;
    // As the server decodes: the next token stays on the GPU (`extendIds` reads it back).
    var g = mlx.mlx_array_new_data(&tok, &[_]c_int{1}, 1, .uint32);
    defer _ = mlx.mlx_array_free(g);
    for (0..n) |k| {
        const t0 = iou.nowUsMonotonic(io);
        const l = try extendIds(m, gpa, &st, .{ .gpu = g }, .last, null);
        var o = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_argmax_axis(&o, l, -1, false, mlx.gpuStream()));
        _ = mlx.mlx_array_free(g);
        g = o;
        _ = mlx.mlx_array_free(l);
        total[k] = iou.nowUsMonotonic(io) - t0;
    }
    // Pipelined steps hand time to each other: the mean is the throughput.
    const steady = total[warm..];
    var sum: i64 = 0;
    for (steady) |t| sum += t;
    std.mem.sort(i64, steady, {}, std.sort.asc(i64));
    const mean: f64 = @as(f64, @floatFromInt(sum)) / @as(f64, @floatFromInt(steady.len)) / 1000;
    std.debug.print("[step] ctx {d}: mean step {d:.2} ms, p10 {d:.2}, p90 {d:.2} -> {d:.1} tok/s\n", .{
        ctx, mean, @as(f64, @floatFromInt(steady[steady.len / 10])) / 1000, @as(f64, @floatFromInt(steady[steady.len * 9 / 10])) / 1000, 1000.0 / mean,
    });
}

test "dsv41 DSpark round: draft, verify and finish timed apart, greedy (DSV41_ROUND)" {
    // DSV41_ROUND = a pack dir; DSV41_STEP_CTX prompt tokens first (default 1024).
    const dir = std.mem.span(std.c.getenv("DSV41_ROUND") orelse return error.SkipZigTest);
    const ctx = if (std.c.getenv("DSV41_STEP_CTX")) |v| try std.fmt.parseInt(usize, std.mem.span(v), 10) else 1024;
    const gpa = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const cfg = try testConfig(io, dir);
    var w = try loadPack(io, gpa, dir, false);
    defer w.deinit();
    const m = try init(gpa, &cfg, &w, mlx.gpuStream(), .{ .pack_dir = dir, .head_8bit = true, .dspark = true });
    defer m.deinit();
    const prompt = try gpa.alloc(u32, ctx);
    defer gpa.free(prompt);
    for (prompt, 0..) |*t, k| t.* = @intCast((k * 7919 + 13) % @min(m.vocab, 100000));
    if (std.c.getenv("DSV41_ROUND_TEXT")) |tp| { // real prose: generated n-grams are new to the Engram tables
        var tok = try @import("../../sdk/tokenizer/tokenizer.zig").loadTokenizer(io, gpa, dir);
        defer tok.deinit();
        const off = if (std.c.getenv("DSV41_ROUND_OFFSET")) |v| try std.fmt.parseInt(usize, std.mem.span(v), 10) else 0;
        const text = try std.Io.Dir.cwd().readFileAlloc(io, std.mem.span(tp), gpa, .limited(64 << 20));
        defer gpa.free(text);
        const ids = try tok.encode(gpa, text[off..@min(text.len, off + ctx * 8)]);
        defer gpa.free(ids);
        if (ids.len < ctx) return error.SkipZigTest;
        @memcpy(prompt, ids[0..ctx]);
    }
    var st = try initState(m, gpa);
    defer st.deinit();
    var t1: u32 = blk: {
        const l = try meterPrefill(m, gpa, &st, prompt);
        defer _ = mlx.mlx_array_free(l);
        break :blk try argmaxHost(l);
    };
    const iou = @import("../../sdk/util/io_util.zig");
    const n = 48;
    const warm = 8;
    var ms: [3]f64 = @splat(0); // draft (build + run + read), verify (+ argmax read), finish
    var accepted: usize = 0;
    for (0..n) |k| {
        const t0 = iou.nowUsMonotonic(io);
        var d = try dsparkDraft(m, gpa, &st, t1);
        defer d.deinit(gpa);
        const t_d = iou.nowUsMonotonic(io);
        var pending = try dsparkBeginWith(m, gpa, &st, t1, &d);
        defer pending.deinit();
        var sc = Scope.init(gpa, m.s);
        defer sc.deinit();
        const best = try hostI32(try sc.astype(try sc.argmax(pending.vl_g, -1), .int32));
        defer gpa.free(best);
        const t_v = iou.nowUsMonotonic(io);
        var a: usize = 0;
        while (a < pending.b and @as(u32, @intCast(best[a])) == d.ids[a + 1]) a += 1;
        var r = try dsparkFinish(m, gpa, &st, &pending, a, @intCast(best[a]));
        r.deinit(gpa);
        t1 = @intCast(best[a]);
        if (k < warm) continue;
        ms[0] += @floatFromInt(t_d - t0);
        ms[1] += @floatFromInt(t_v - t_d);
        ms[2] += @floatFromInt(iou.nowUsMonotonic(io) - t_v);
        accepted += a;
    }
    const rounds: f64 = @floatFromInt(n - warm);
    for (&ms) |*v| v.* /= rounds * 1000;
    std.debug.print("[round] ctx {d}: draft {d:.2} ms, verify {d:.2} ms, finish {d:.2} ms, {d:.2} accepted/round -> {d:.1} tok/s\n", .{
        ctx, ms[0], ms[1], ms[2], @as(f64, @floatFromInt(accepted)) / rounds, (@as(f64, @floatFromInt(accepted)) / rounds + 1) * 1000 / (ms[0] + ms[1] + ms[2]),
    });
}

/// Prints, for each piece of `commitRows` (main_proj, its norm, each stage's wkv and window row), whether the first `k`
/// rows of a 6-row call are the bits of a `k`-row call: what `syncRound`'s all-rows commit needs to equal the host's.
fn commitRowsInvariance(m: *Dsv41Model, gpa: std.mem.Allocator) !void {
    const ds = &(m.dspark orelse return);
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    const R = 6;
    const width = m.cfg.hidden_size * m.cfg.dsv4_n_dspark_target_layers;
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, 7));
    var mh = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mh);
    try mlx.check(mlx.mlx_random_normal(&mh, &[_]c_int{ R, ci(width) }, 2, .float32, 0, 1, key, m.s));
    const x = try sc.astype(mh, m.act);
    for (1..R) |k| {
        const part = try sc.slice(x, 0, 0, k);
        const full_p = try sc.astype(try ds.main_proj.apply(&sc, x), .float32);
        const part_p = try sc.astype(try ds.main_proj.apply(&sc, part), .float32);
        const full_x = try sc.rms(try ds.main_proj.apply(&sc, x), ds.main_norm, m.cfg.rms_norm_eps);
        const part_x = try sc.slice(full_x, 0, 0, k);
        var same: [8]bool = @splat(true);
        same[0] = try bitsEq(&sc, try sc.slice(full_p, 0, 0, k), part_p);
        same[1] = try bitsEq(&sc, part_x, try sc.rms(try ds.main_proj.apply(&sc, part), ds.main_norm, m.cfg.rms_norm_eps));
        for (0..@min(m.n_mtp, 3)) |si| {
            const ly = &m.layers[m.n_layers + si];
            const wf = try ly.wkv.apply(&sc, full_x);
            const wp = try ly.wkv.apply(&sc, part_x);
            same[2 + si] = try bitsEq(&sc, try sc.slice(wf, 0, 0, k), wp);
            const kf = try kvRow(&sc, m, ly, m.rope_plain.fwd, wf, try sc.i(100));
            const kp = try kvRow(&sc, m, ly, m.rope_plain.fwd, try sc.slice(wf, 0, 0, k), try sc.i(100));
            same[5 + si] = try bitsEq(&sc, try sc.slice(kf, 0, 0, k), kp);
        }
        std.debug.print("[spec-sync] commit rows: the first {d} of 6 rows equal a {d}-row call: main_proj {}, norm {}, wkv {} {} {}, window row {} {} {}\n", .{ k, k, same[0], same[1], same[2], same[3], same[4], same[5], same[6], same[7] });
    }
}

fn bitsEq(sc: *Scope, a: A, b: A) !bool {
    const xa32 = try sc.astype(a, .float32);
    const xb32 = try sc.astype(b, .float32);
    try evalAll(&.{ xa32, xb32 });
    const n = mlx.mlx_array_size(xa32);
    if (n != mlx.mlx_array_size(xb32)) return false;
    const contig_a = try sc.op1(mlx.mlx_copy, xa32);
    const contig_b = try sc.op1(mlx.mlx_copy, xb32);
    try evalAll(&.{ contig_a, contig_b });
    const xa = mlx.mlx_array_data_float32(contig_a).?[0..n];
    const xb = mlx.mlx_array_data_float32(contig_b).?[0..n];
    return std.mem.eql(u32, @ptrCast(xa), @ptrCast(xb));
}

/// One `specSyncRun` round's record: the draft's ids and confidence bits, then what the round kept.
const SyncRec = struct { ids: [17]u32 = @splat(0), conf: [16]u32 = @splat(0), len: usize = 0, tokens: [17]u32 = @splat(0), n_tok: usize = 0, accepted: u32 = 0, next: u32 = 0 };

/// `rounds` greedy rounds from `prompt` on a new state as the engine's policy step runs them, into `out`: the stages'
/// draft cut to a width that cycles 0..B, every fifth round capped at one accept, every seventh a synthetic draft
/// (a copy round: no stage draft) and every ninth a plain tick between rounds.
fn specSyncRun(m: *Dsv41Model, gpa: std.mem.Allocator, prompt: []const u32, out: []SyncRec) !void {
    var st = try initState(m, gpa);
    defer st.deinit();
    var t1: u32 = blk: {
        const l = try meterPrefill(m, gpa, &st, prompt);
        defer _ = mlx.mlx_array_free(l);
        break :blk try argmaxHost(l);
    };
    const B = m.ds_block;
    for (out, 0..) |*rec, k| {
        if (k % 9 == 8) {
            const l = try extend(m, gpa, &st, &.{t1}, .last);
            defer _ = mlx.mlx_array_free(l);
            rec.tokens[0] = t1;
            rec.n_tok = 1;
            t1 = try argmaxHost(l);
            rec.next = t1;
            continue;
        }
        var d = if (k % 7 == 6) try verifyRowsDraft(gpa, m, 3) else try dsparkDraft(m, gpa, &st, t1);
        defer d.deinit(gpa);
        if (k % 7 == 6) d.ids[0] = t1 else d.len = @min(d.len, k % (B + 1));
        rec.len = d.len;
        @memcpy(rec.ids[0 .. d.len + 1], d.ids[0 .. d.len + 1]);
        for (d.confidence, 0..) |c, j| rec.conf[j] = @bitCast(c);
        var r = try dsparkRoundWith(m, gpa, &st, t1, &d, if (k % 5 == 4) 1 else std.math.maxInt(usize));
        defer r.deinit(gpa);
        @memcpy(rec.tokens[0..r.tokens.len], r.tokens);
        rec.n_tok = r.tokens.len;
        rec.accepted = r.accepted;
        rec.next = r.next_token;
        t1 = r.next_token;
    }
}

test "dsv41 spec sync: GPU-accept rounds keep the host rounds' tokens, accepts and next tokens, and their drafts' bits but for DRAFT_QKV's row-count rounding; a planted position fails (DSV41_SPEC_SYNC)" {
    // DSV41_SPEC_SYNC = a pack dir; DSV41_STEP_CTX prompt tokens first (default 1024, at least the sliding window).
    const dir = std.mem.span(std.c.getenv("DSV41_SPEC_SYNC") orelse return error.SkipZigTest);
    const ctx = if (std.c.getenv("DSV41_STEP_CTX")) |v| try std.fmt.parseInt(usize, std.mem.span(v), 10) else 1024;
    const gpa = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const cfg = try testConfig(io, dir);
    var w = try loadPack(io, gpa, dir, false);
    defer w.deinit();
    const m = try init(gpa, &cfg, &w, mlx.gpuStream(), .{ .pack_dir = dir, .head_8bit = true, .dspark = true });
    defer m.deinit();
    try testing.expect(ctx + 1 >= m.cfg.sliding_window);
    try commitRowsInvariance(m, gpa);
    const prompt = try gpa.alloc(u32, ctx);
    defer gpa.free(prompt);
    // a repeated run of 61 ids: the stages draft its continuation, so rounds keep drafts and roll others back
    for (prompt, 0..) |*t, k| t.* = @intCast(((k % 61) * 7919 + 13) % @min(m.vocab, 100000));
    const N = 40;
    var host: [N]SyncRec = @splat(.{});
    var gpu: [N]SyncRec = @splat(.{});
    var plant: [N]SyncRec = @splat(.{});
    {
        const off = env.override(.MLX_SERVE_DSV41_SPEC_SYNC, "0");
        defer off.restore();
        try specSyncRun(m, gpa, prompt, &host);
    }
    try testing.expectEqual(@as(u64, 0), sync_rounds.load(.monotonic));
    const on = env.override(.MLX_SERVE_DSV41_SPEC_SYNC, "1");
    defer on.restore();
    try specSyncRun(m, gpa, prompt, &gpu);
    const taken = sync_rounds.load(.monotonic);
    const collected = sync_collects.load(.monotonic);
    // `MLX_SERVE_DSV41_SPEC_ENGRAM_AHEAD` on: the GPU rounds' verifies gate the kv made behind their drafts.
    std.debug.print("[spec-sync] MLX_SERVE_DSV41_DRAFT_POS_ONCE {}: {d} drafts made their slots and positions once\n", .{ lev.onUnlessZero(.DRAFT_POS_ONCE), draft_pos_once_runs.load(.monotonic) });
    if (lev.onUnlessZero(.DRAFT_POS_ONCE)) try testing.expect(draft_pos_once_runs.load(.monotonic) > 0);
    const ahead = eng_ahead_served.load(.monotonic);
    std.debug.print("[spec-sync] SPEC_ENGRAM_AHEAD {} ({s}): kv launched behind {d} drafts, taken up with {d}; {d} verify Engram writes took it\n", .{ engAheadOn(), engAheadWhyNot(m) orelse "serves", eng_ahead_launched.load(.monotonic), eng_ahead_taken.load(.monotonic), ahead });
    if (engAheadOn()) try testing.expect(ahead > 0);
    // What a round keeps (its tokens, accepted drafts and next token, the draft's width) is exact. The drafts' ids and
    // confidences are too, but under `MLX_SERVE_DSV41_DRAFT_QKV`: `syncRound` writes every verify row's window rows,
    // and the stage's wkv (a row view of the fused q_kv) rounds a row differently at another row count, so a draft
    // after a partial accept may differ in its last bits (rounding of proposals, never of what is kept).
    var bad: usize = 0;
    var draft_bits: usize = 0;
    var accepted: usize = 0;
    for (host, gpu, 0..) |h, g, k| {
        accepted += h.accepted;
        const kept = h.len == g.len and h.accepted == g.accepted and h.next == g.next and h.n_tok == g.n_tok and std.mem.eql(u32, &h.tokens, &g.tokens);
        const drafts = std.mem.eql(u32, &h.ids, &g.ids) and std.mem.eql(u32, &h.conf, &g.conf);
        bad += @intFromBool(!kept);
        draft_bits += @intFromBool(!drafts);
        if (!kept or !drafts) std.debug.print("[spec-sync] round {d} differs ({s}): host len {d} acc {d} next {d}, gpu len {d} acc {d} next {d}\n", .{ k, if (!kept) "kept" else "draft bits", h.len, h.accepted, h.next, g.len, g.accepted, g.next });
    }
    const qkv = lev.onUnlessZero(.DRAFT_QKV);
    // Rounds 0..N less the plain ticks take the GPU accept; every stage draft after a GPU round is the queued one.
    var want_rounds: u64 = 0;
    var want_collects: u64 = 0;
    for (0..N) |k| {
        if (k % 9 == 8) continue;
        want_rounds += 1;
        const prev_gpu = k > 0 and (k - 1) % 9 != 8;
        if (k % 7 != 6 and prev_gpu) want_collects += 1;
    }
    std.debug.print("[spec-sync] ctx {d}: {d} rounds, {d} differ in what they keep, {d} in their drafts' bits (DRAFT_QKV {}); GPU-accept rounds {d} (want {d}), queued drafts collected {d} (want {d}); {d} drafts accepted\n", .{ ctx, N, bad, draft_bits, qkv, taken, want_rounds, collected, want_collects, accepted });
    try testing.expectEqual(@as(usize, 0), bad);
    if (!qkv) try testing.expectEqual(@as(usize, 0), draft_bits);
    try testing.expectEqual(want_rounds, taken);
    try testing.expectEqual(want_collects, collected);
    try testing.expect(accepted > 0);
    // The plant: the queued draft one position on. Its drafts must differ from the host rounds'.
    sync_plant = 1;
    defer sync_plant = 0;
    try specSyncRun(m, gpa, prompt, &plant);
    var planted: usize = 0;
    for (host, plant) |h, p| planted += @intFromBool(!std.mem.eql(u32, &h.conf, &p.conf) or !std.mem.eql(u32, &h.ids, &p.ids));
    std.debug.print("[spec-sync] planted position: {d} of {d} drafts differ (unplanted {d})\n", .{ planted, N, draft_bits });
    try testing.expect(planted > 0 and planted > 4 * draft_bits);
}

test "dsv41 spec engram ahead: on the pack's Engram tables the verify write from the kv made ahead (t1 and 4 drafts hashed on the GPU, the wrapped tables' rows, wkv over 5 rows) is the served verify write word for word at every width it serves (2..5 rows); 1 and 6 rows keep the served write, which the ahead rows do not give; rotated rows fail (DSV41_SPEC_SYNC)" {
    const dir = std.mem.span(std.c.getenv("DSV41_SPEC_SYNC") orelse return error.SkipZigTest);
    const gpa = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const cfg = try testConfig(io, dir);
    var w = try loadPack(io, gpa, dir, false);
    defer w.deinit();
    const m = try init(gpa, &cfg, &w, mlx.gpuStream(), .{ .pack_dir = dir, .head_8bit = true, .dspark = true });
    defer m.deinit();
    if (engAheadWhyNot(m)) |why| std.debug.print("[engram-ahead pack] the switch declines: {s}\n", .{why});
    try testing.expect(engAheadServes(m));
    const s = m.s;
    const hc = m.cfg.dsv4_hc_mult;
    const d = m.cfg.hidden_size;
    const nc = m.hash.?.cols();
    const nt = m.engrams.len * nc;
    var prng = std.Random.DefaultPrng.init(0xA4EAD);
    const rng = prng.random();
    const vocab: u32 = @intCast(@min(m.vocab, 100000));
    var equal: usize = 0;
    var kept: [7]usize = @splat(0);
    for (0..3) |seed| {
        _ = seed;
        var hist: [64]u32 = undefined;
        for (&hist) |*v| v.* = m.compressedId(rng.uintLessThan(u32, vocab), false);
        var toks: [6]u32 = undefined;
        var comp: [6]u32 = undefined;
        for (&toks, &comp) |*t, *c| {
            t.* = rng.uintLessThan(u32, vocab);
            c.* = m.compressedId(t.*, false);
        }
        var sc = Scope.init(gpa, s);
        defer sc.deinit();
        const page = std.heap.pageSize();
        // The kv over 5 rows (the switch's) and over 6 (what a 6-row verify would read), each Engram layer.
        var kv: [2][engram.MAX_LAYERS]A = undefined;
        for ([_]usize{ eng_ahead_rows, 6 }, 0..) |rows, ri| {
            const t = try sc.keep(mlx.mlx_array_new_data(&toks, &[_]c_int{@intCast(rows)}, 1, .uint32));
            const ids = try dkern.engram_ids.rowsMany(&sc, &m.hash.?, &m.engram_ids.?, &hist, t, 0);
            for (m.engrams, 0..) |*e, ek| {
                const g = e.gpu.?;
                const tb = &e.table;
                const geo: dkern.engram_kv.Geo = .{ .w_base = tb.w_off % page, .w_stride = tb.w_stride, .s_base = tb.s_off % page, .s_stride = tb.s_stride };
                const gw = geo.words();
                const ga = try sc.keep(mlx.mlx_array_new_data(&gw, &[_]c_int{6}, 1, .uint32));
                const mine = try sc.reshape(try sc.slice(ids, 1, ek * nc, (ek + 1) * nc), &.{ci(rows * nc)});
                const tr = (try dkern.engram_kv.gatherRows(&sc, .{ .hd = tb.head_dim, .tb = tb.bits }, g[0], g[1], mine, ga)) orelse return error.Declined;
                kv[ri][ek] = try engramWkv(&sc, e, try sc.reshape(tr, &.{ ci(rows), -1 }));
            }
        }
        for (1..7) |R| for (m.engrams, 0..) |*e, ek| {
            var key = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(key);
            try mlx.check(mlx.mlx_random_key(&key, rng.int(u32)));
            var xr = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_random_normal(&xr, &[_]c_int{ ci(R), ci(hc), ci(d) }, 3, .bfloat16, 0, 1, key, s));
            const x = try sc.keep(xr);
            // The served verify write: the host's ids, the rows read from the table, engramWrite over R rows.
            var host: [6 * engram.MAX_LAYERS * engram.MAX_COLS]u32 = undefined;
            m.hash.?.rows(&hist, comp[0..R], host[0 .. R * nt]);
            var mine: [6 * engram.MAX_COLS]u32 = undefined;
            for (0..R) |r| @memcpy(mine[r * nc ..][0..nc], host[r * nt + ek * nc ..][0..nc]);
            const rows = try sc.keep(try e.table.gather(gpa, mine[0 .. R * nc], s));
            const want = try engramWrite(&sc, m, e, x, try sc.reshape(rows, &.{ ci(R), -1 }), kernelAt(m, .engram, R, true));
            const src = if (R <= eng_ahead_rows) kv[0][ek] else kv[1][ek];
            const got = try engramGate(&sc, m, e.qk, x, try sc.slice(src, 0, 0, R));
            const a = try hostF32(got);
            defer gpa.free(a);
            const b = try hostF32(want);
            defer gpa.free(b);
            var differ: usize = 0;
            for (a, b) |u, v| differ += @intFromBool(@as(u32, @bitCast(u)) != @as(u32, @bitCast(v)));
            const serves = R >= 2 and R <= eng_ahead_rows;
            std.debug.print("[engram-ahead pack] rows {d} table {d} ({s}): {d} of {d} words differ from the served write\n", .{ R, ek, if (serves) "served from the 5-row kv" else "not served: the verify keeps its own wkv", differ, b.len });
            if (serves) {
                try testing.expectEqual(@as(usize, 0), differ);
                equal += 1;
            } else kept[R] += differ;
            if (R == 3) {
                const k3 = try sc.slice(kv[0][ek], 0, 0, 3);
                const rot = try engramGate(&sc, m, e.qk, x, try sc.concat(&.{ try sc.slice(k3, 0, 1, 3), try sc.slice(k3, 0, 0, 1) }, 0));
                const p = try hostF32(rot);
                defer gpa.free(p);
                var planted: usize = 0;
                for (p, b) |u, v| planted += @intFromBool(@as(u32, @bitCast(u)) != @as(u32, @bitCast(v)));
                try testing.expect(planted > b.len / 2);
            }
        };
    }
    std.debug.print("[engram-ahead pack] {d} served cases equal; the ahead rows at 1 row differ in {d} words, at 6 rows in {d} (those widths keep the served write)\n", .{ equal, kept[1], kept[6] });
    try testing.expectEqual(@as(usize, 3 * (eng_ahead_rows - 1) * m.engrams.len), equal);
}

/// `DSV41_VERIFY_ROWS`' draft: `b` synthetic ids after the verify's first row.
fn verifyRowsDraft(gpa: std.mem.Allocator, m: *const Dsv41Model, b: usize) !DsparkDraft {
    const ids = try gpa.alloc(u32, b + 1);
    for (ids, 0..) |*t, k| t.* = @intCast((k * 104729 + 7) % @min(m.vocab, 100000));
    return .{ .ids = ids, .len = b, .logits = &.{}, .confidence = &.{} };
}

test "dsv41 verify width: time of a verify block per draft count (DSV41_VERIFY_ROWS)" {
    // DSV41_VERIFY_ROWS = a pack dir; DSV41_STEP_CTX prompt tokens first (default 2048).
    const dir = std.mem.span(std.c.getenv("DSV41_VERIFY_ROWS") orelse return error.SkipZigTest);
    const ctx = if (std.c.getenv("DSV41_STEP_CTX")) |v| try std.fmt.parseInt(usize, std.mem.span(v), 10) else 2048;
    const gpa = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const cfg = try testConfig(io, dir);
    var w = try loadPack(io, gpa, dir, false);
    defer w.deinit();
    const m = try init(gpa, &cfg, &w, mlx.gpuStream(), .{ .pack_dir = dir, .head_8bit = true, .dspark = true });
    defer m.deinit();
    const prompt = try gpa.alloc(u32, ctx);
    defer gpa.free(prompt);
    for (prompt, 0..) |*t, k| t.* = @intCast((k * 7919 + 13) % @min(m.vocab, 100000));
    var st = try initState(m, gpa);
    defer st.deinit();
    const t1: u32 = blk: {
        const l = try meterPrefill(m, gpa, &st, prompt);
        defer _ = mlx.mlx_array_free(l);
        break :blk try argmaxHost(l);
    };
    const iou = @import("../../sdk/util/io_util.zig");
    // Every width once untimed first (its kernels' first calls, and the prefill's buffer cache the first verifies run
    // on), then the widths timed in an order that is not ascending, two rows first and again last.
    for ([_]usize{ 0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 15 }) |b| {
        var d = try verifyRowsDraft(gpa, m, b);
        defer d.deinit(gpa);
        var pending = try dsparkBeginWith(m, gpa, &st, t1, &d);
        defer pending.deinit();
        try mlx.check(mlx.mlx_array_eval(pending.vl_g));
        var r = try dsparkFinish(m, gpa, &st, &pending, 0, 0);
        r.deinit(gpa);
    }
    for ([_]usize{ 1, 3, 0, 5, 2, 4, 15, 7, 12, 8, 11, 9, 10, 1 }) |b| {
        var d = try verifyRowsDraft(gpa, m, b);
        defer d.deinit(gpa);
        var total: i64 = 0;
        var cold: i64 = 0;
        const reps = 12;
        for (0..reps + 3) |k| {
            const t0 = iou.nowUsMonotonic(io);
            var pending = try dsparkBeginWith(m, gpa, &st, t1, &d);
            defer pending.deinit();
            try mlx.check(mlx.mlx_array_eval(pending.vl_g));
            const dt = iou.nowUsMonotonic(io) - t0;
            var r = try dsparkFinish(m, gpa, &st, &pending, 0, 0);
            r.deinit(gpa);
            if (k == 0) cold = dt;
            if (k >= 3) total += dt;
        }
        std.debug.print("[verify] ctx {d} drafts {d} rows {d}: {d:.2} ms warm, {d:.0} ms first call\n", .{ ctx, b, b + 1, @as(f64, @floatFromInt(total)) / reps / 1000, @as(f64, @floatFromInt(cold)) / 1000 });
    }
}

/// `n` plain steps on `st` from its prefill logits `l0`, the token kept on the GPU as the server pipelines it; each step's
/// token and logits hash (and the prefill's) to `DSV41_VERIFY_EXACT_DUMP` when set; `keep` takes the tokens (`n + 1`)
/// and each step's host logits.
fn plainDump(m: *Dsv41Model, gpa: std.mem.Allocator, st: *State, l0: A, n: usize, keep: ?struct { toks: []u32, logits: [][]f32 }) !void {
    const io = std.Io.Threaded.global_single_threaded.io();
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);
    var tok = try argmaxHost(l0);
    {
        const h = try hostF32(l0);
        defer gpa.free(h);
        try out.print(gpa, "prefill {d} {x:0>16}\n", .{ tok, std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(h)) });
    }
    if (keep) |k| k.toks[0] = tok;
    for (0..n) |i| {
        const g = mlx.mlx_array_new_data(&tok, &[_]c_int{1}, 1, .uint32);
        defer _ = mlx.mlx_array_free(g);
        const l = try extendIds(m, gpa, st, .{ .gpu = g }, .last, null);
        defer _ = mlx.mlx_array_free(l);
        const h = try hostF32(l);
        tok = try argmaxHost(l);
        try out.print(gpa, "step {d} {d} {x:0>16}\n", .{ i, tok, std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(h)) });
        if (keep) |k| {
            k.logits[i] = h;
            k.toks[i + 1] = tok;
        } else gpa.free(h);
    }
    if (std.c.getenv("DSV41_VERIFY_EXACT_DUMP")) |p| try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = std.mem.span(p), .data = out.items });
}

test "dsv41 verify exact: on a real pack, every verify row's logits are its plain step's bits (DSV41_VERIFY_EXACT)" {
    // DSV41_VERIFY_EXACT = a pack dir; DSV41_STEP_CTX prompt tokens first (default 17639); DSV41_ROUND_TEXT a text;
    // DSV41_VERIFY_EXACT_STEPS plain steps (default 120); DSV41_VERIFY_EXACT_DUMP a file for each plain step's token and
    // logits hash; DSV41_VERIFY_EXACT_NODSPARK the stages left unloaded, plain steps only (two runs' dumps compare).
    const dir = std.mem.span(std.c.getenv("DSV41_VERIFY_EXACT") orelse return error.SkipZigTest);
    const stages = std.c.getenv("DSV41_VERIFY_EXACT_NODSPARK") == null;
    const xv = env.override(.MLX_SERVE_DSV41_EXACT, "1");
    defer xv.restore();
    const ctx = if (std.c.getenv("DSV41_STEP_CTX")) |v| try std.fmt.parseInt(usize, std.mem.span(v), 10) else 17639;
    const gpa = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const cfg = try testConfig(io, dir);
    var w = try loadPack(io, gpa, dir, false);
    defer w.deinit();
    const m = try init(gpa, &cfg, &w, mlx.gpuStream(), .{ .pack_dir = dir, .head_8bit = true, .dspark = stages });
    defer m.deinit();
    const prompt = try gpa.alloc(u32, ctx);
    defer gpa.free(prompt);
    for (prompt, 0..) |*t, k| t.* = @intCast((k * 7919 + 13) % @min(m.vocab, 100000));
    if (std.c.getenv("DSV41_ROUND_TEXT")) |tp| {
        var tok = try @import("../../sdk/tokenizer/tokenizer.zig").loadTokenizer(io, gpa, dir);
        defer tok.deinit();
        const text = try std.Io.Dir.cwd().readFileAlloc(io, std.mem.span(tp), gpa, .limited(64 << 20));
        defer gpa.free(text);
        const ids = try tok.encode(gpa, text);
        defer gpa.free(ids);
        if (ids.len < ctx) return error.SkipZigTest;
        @memcpy(prompt, ids[0..ctx]);
    }
    if (!stages) {
        var sp = try initState(m, gpa);
        defer sp.deinit();
        const l0 = try meterPrefill(m, gpa, &sp, prompt);
        defer _ = mlx.mlx_array_free(l0);
        try plainDump(m, gpa, &sp, l0, if (std.c.getenv("DSV41_VERIFY_EXACT_STEPS")) |v| try std.fmt.parseInt(usize, std.mem.span(v), 10) else 120, null);
        return;
    }
    // Two states from one prompt: plain steps on one (the server's pipelined token), verifies of those tokens on the other.
    var sa = try initState(m, gpa);
    defer sa.deinit();
    var sb = try initState(m, gpa);
    defer sb.deinit();
    const la = try meterPrefill(m, gpa, &sa, prompt);
    defer _ = mlx.mlx_array_free(la);
    const lb = try meterPrefill(m, gpa, &sb, prompt);
    defer _ = mlx.mlx_array_free(lb);
    const pa = try hostF32(la);
    defer gpa.free(pa);
    const pb = try hostF32(lb);
    defer gpa.free(pb);
    try testing.expect(std.mem.eql(u8, std.mem.sliceAsBytes(pa), std.mem.sliceAsBytes(pb)));
    const n = if (std.c.getenv("DSV41_VERIFY_EXACT_STEPS")) |v| try std.fmt.parseInt(usize, std.mem.span(v), 10) else 120;
    const toks = try gpa.alloc(u32, n + 1);
    defer gpa.free(toks);
    toks[0] = try argmaxHost(la);
    const logits = try gpa.alloc([]f32, n);
    defer {
        for (logits) |l| gpa.free(l);
        gpa.free(logits);
    }
    try plainDump(m, gpa, &sa, la, n, .{ .toks = toks, .logits = logits });
    // As a served round runs: the stages draft (their tokens discarded), then a verify of the plain tokens, R = 1..6
    // rows; every third round keeps one row fewer than it verified (a rollback), every seventh is a plain tick instead.
    var at: usize = 0;
    var round: usize = 0;
    var bad_rows: usize = 0;
    var first_bad: ?[3]usize = null;
    var per_r: [dkern.max_rows + 1][2]usize = @splat(.{ 0, 0 });
    while (at < n) : (round += 1) {
        if (round % 7 == 6) {
            const gt = mlx.mlx_array_new_data(&toks[at], &[_]c_int{1}, 1, .uint32);
            defer _ = mlx.mlx_array_free(gt);
            const l = try extendIds(m, gpa, &sb, .{ .gpu = gt }, .last, null);
            defer _ = mlx.mlx_array_free(l);
            const got = try hostF32(l);
            defer gpa.free(got);
            per_r[0][0] += 1;
            if (!std.mem.eql(u8, std.mem.sliceAsBytes(got), std.mem.sliceAsBytes(logits[at]))) {
                per_r[0][1] += 1;
                bad_rows += 1;
                if (first_bad == null) first_bad = .{ at, 0, 0 };
                if (bad_rows <= 12) std.debug.print("[verify-exact] step {d} (round {d}, a plain tick) differs\n", .{ at, round });
            }
            at += 1;
            continue;
        }
        {
            var dr = try dsparkDraft(m, gpa, &sb, toks[at]);
            dr.deinit(gpa);
        }
        const R = @min(1 + round % dkern.max_rows, n - at);
        const ids = try gpa.alloc(u32, R);
        @memcpy(ids, toks[at..][0..R]);
        var d: DsparkDraft = .{ .ids = ids, .len = R - 1, .logits = &.{}, .confidence = &.{} };
        defer d.deinit(gpa);
        var pending = try dsparkBeginWith(m, gpa, &sb, toks[at], &d);
        defer pending.deinit();
        const vl = try hostF32(pending.vl_g);
        defer gpa.free(vl);
        const V = logits[0].len;
        for (0..R) |r| {
            const want = logits[at + r];
            const got = vl[r * V ..][0..V];
            var diff: usize = 0;
            for (want, got) |x, y| diff += @intFromBool(@as(u32, @bitCast(x)) != @as(u32, @bitCast(y)));
            per_r[R][0] += 1;
            if (diff > 0) {
                per_r[R][1] += 1;
                bad_rows += 1;
                if (first_bad == null) first_bad = .{ at + r, R, r };
                if (bad_rows <= 12) std.debug.print("[verify-exact] step {d} (round {d}, R={d}, row {d}): {d} of {d} logits differ\n", .{ at + r, round, R, r, diff, V });
            }
        }
        const keep = if (round % 3 == 2 and R > 1) R - 1 else R;
        var res = try dsparkFinish(m, gpa, &sb, &pending, keep - 1, toks[at + keep]);
        res.deinit(gpa);
        at += keep;
    }
    for (0..dkern.max_rows + 1) |R| std.debug.print("[verify-exact] ctx {d} R={d}{s}: {d} of {d} rows differ\n", .{ ctx, R, if (R == 0) " (plain ticks)" else "", per_r[R][1], per_r[R][0] });
    if (first_bad) |f| std.debug.print("[verify-exact] first differing row: step {d} (R={d}, row {d})\n", .{ f[0], f[1], f[2] });
    std.debug.print("[verify-exact] ctx {d}: Engram slot kernel {s}; {d} exact misses\n", .{ ctx, if (m.engram_ids != null) "armed (ENGRAM_GPU_IDS)" else "off", m.exact_misses });
    try testing.expectEqual(@as(usize, 0), bad_rows);
    try testing.expectEqual(@as(u64, 0), m.exact_misses);
}

test "dsv41 group: greedy DSpark group rounds against batched plain steps, by states (DSV41_GROUP)" {
    // DSV41_GROUP = a pack dir; DSV41_ROUND_TEXT = a text whose stretches are the states' prompts (else synthetic
    // ids); DSV41_STEP_CTX prompt tokens a state (default 1024).
    const dir = std.mem.span(std.c.getenv("DSV41_GROUP") orelse return error.SkipZigTest);
    const ctx = if (std.c.getenv("DSV41_STEP_CTX")) |v| try std.fmt.parseInt(usize, std.mem.span(v), 10) else 1024;
    const gpa = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const iou = @import("../../sdk/util/io_util.zig");
    const cfg = try testConfig(io, dir);
    var w = try loadPack(io, gpa, dir, false);
    defer w.deinit();
    const m = try init(gpa, &cfg, &w, mlx.gpuStream(), .{ .pack_dir = dir, .head_8bit = true, .dspark = true });
    defer m.deinit();
    const max_n = 4;
    var sts: [max_n]State = undefined;
    var ptrs: [max_n]*State = undefined;
    var t1s: [max_n]u32 = undefined;
    const gens: [max_n]u64 = @splat(0);
    var text_ids: []u32 = &.{};
    defer gpa.free(text_ids);
    if (std.c.getenv("DSV41_ROUND_TEXT")) |tp| {
        var tok = try @import("../../sdk/tokenizer/tokenizer.zig").loadTokenizer(io, gpa, dir);
        defer tok.deinit();
        const text = try std.Io.Dir.cwd().readFileAlloc(io, std.mem.span(tp), gpa, .limited(64 << 20));
        defer gpa.free(text);
        text_ids = try tok.encode(gpa, text);
        if (text_ids.len < ctx * max_n) return error.SkipZigTest;
    }
    for (0..max_n) |k| {
        const prompt = try gpa.alloc(u32, ctx);
        defer gpa.free(prompt);
        if (text_ids.len > 0) {
            @memcpy(prompt, text_ids[k * (text_ids.len - ctx) / max_n ..][0..ctx]);
        } else for (prompt, 0..) |*t, i| {
            t.* = @intCast((i * 7919 + 13 + k * 104729) % @min(m.vocab, 100000));
        }
        sts[k] = try initState(m, gpa);
        ptrs[k] = &sts[k];
        const l = try meterPrefill(m, gpa, &sts[k], prompt);
        defer _ = mlx.mlx_array_free(l);
        t1s[k] = try argmaxHost(l);
    }
    defer for (&sts) |*st| st.deinit();
    const rounds = 24;
    const warm = 4;
    for ([_]usize{ 1, 2, 3, 4 }) |n| {
        // Batched plain: one greedy token a state a step.
        var plain_us: i64 = 0;
        for (0..rounds + warm) |r| {
            var chunks: [max_n][]const u32 = undefined;
            for (chunks[0..n], t1s[0..n]) |*ch, *t| ch.* = t[0..1];
            const t0 = iou.nowUsMonotonic(io);
            const l = try extendBatched(m, gpa, ptrs[0..n], gens[0..n], chunks[0..n], false);
            defer _ = mlx.mlx_array_free(l);
            var sc = Scope.init(gpa, m.s);
            defer sc.deinit();
            const best = try hostI32(try sc.astype(try sc.argmax(l, -1), .int32));
            defer gpa.free(best);
            for (t1s[0..n], best) |*t, b| t.* = @intCast(b);
            if (r >= warm) plain_us += iou.nowUsMonotonic(io) - t0;
        }
        // Group rounds: every state's stage block, all of it verified, greedy accept.
        var us: [3]i64 = @splat(0); // draft, verify (+ the argmax read), finish
        var tokens: usize = 0;
        var rows: usize = 0;
        for (0..rounds + warm) |r| {
            var drafts: [max_n]DsparkDraft = undefined;
            const t0 = iou.nowUsMonotonic(io);
            try dsparkDraftBatched(m, gpa, ptrs[0..n], gens[0..n], t1s[0..n], false, drafts[0..n]);
            defer for (drafts[0..n]) |*d| d.deinit(gpa);
            const t_d = iou.nowUsMonotonic(io);
            var chunks: [max_n][]const u32 = undefined;
            for (chunks[0..n], drafts[0..n]) |*ch, d| ch.* = d.ids[0..@min(d.len + 1, region_rows / n)];
            const l = try extendBatched(m, gpa, ptrs[0..n], gens[0..n], chunks[0..n], true);
            defer _ = mlx.mlx_array_free(l);
            var sc = Scope.init(gpa, m.s);
            defer sc.deinit();
            const best = try hostI32(try sc.astype(try sc.argmax(l, -1), .int32));
            defer gpa.free(best);
            const t_v = iou.nowUsMonotonic(io);
            var off: usize = 0;
            for (0..n) |k| {
                const ch = chunks[k];
                var a: usize = 0;
                while (a + 1 < ch.len and @as(u32, @intCast(best[off + a])) == ch[a + 1]) a += 1;
                try finishVerify(m, gpa, ptrs[k], a + 1);
                t1s[k] = @intCast(best[off + a]);
                if (r >= warm) tokens += a + 1;
                if (r >= warm) rows += ch.len;
                off += ch.len;
            }
            if (r < warm) continue;
            us[0] += t_d - t0;
            us[1] += t_v - t_d;
            us[2] += iou.nowUsMonotonic(io) - t_v;
        }
        const plain_ms = @as(f64, @floatFromInt(plain_us)) / rounds / 1000;
        const round_ms = @as(f64, @floatFromInt(us[0] + us[1] + us[2])) / rounds / 1000;
        std.debug.print("[group] ctx {d} states {d}: plain step {d:.2} ms = {d:.1} tok/s | round {d:.2} ms (draft {d:.2}, verify {d:.2} of {d:.1} rows, finish {d:.2}), {d:.2} tokens a state = {d:.1} tok/s\n", .{
            ctx,                                                        n,
            plain_ms,                                                   @as(f64, @floatFromInt(n)) * 1000 / plain_ms,
            round_ms,                                                   @as(f64, @floatFromInt(us[0])) / rounds / 1000,
            @as(f64, @floatFromInt(us[1])) / rounds / 1000,             @as(f64, @floatFromInt(rows)) / rounds,
            @as(f64, @floatFromInt(us[2])) / rounds / 1000,             @as(f64, @floatFromInt(tokens)) / rounds / @as(f64, @floatFromInt(n)),
            @as(f64, @floatFromInt(tokens)) * 1000 / rounds / round_ms,
        });
    }
}

/// A meter's prompt in the server's widest chunk, the buffer cache released after each: one call over a long prompt
/// holds its whole transient at once and can starve the OS on a 256 GB Mac. The last chunk's logits.
fn meterPrefill(m: *Dsv41Model, gpa: std.mem.Allocator, st: *State, prompt: []const u32) !A {
    const chunk: usize = 8192;
    var at: usize = 0;
    while (true) {
        const end = @min(prompt.len, at + chunk);
        const l = try extend(m, gpa, st, prompt[at..end], .last);
        if (end == prompt.len) return l;
        try mlx.check(mlx.mlx_array_eval(l));
        _ = mlx.mlx_array_free(l);
        _ = mlx.mlx_clear_cache();
        at = end;
    }
}

fn argmaxHost(l: A) !u32 {
    var o = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(o);
    try mlx.check(mlx.mlx_argmax_axis(&o, l, -1, false, mlx.gpuStream()));
    try mlx.check(mlx.mlx_array_eval(o));
    return @intCast((mlx.mlx_array_data_uint32(o) orelse return error.NoData)[0]);
}

test "dsv41 snapshot: survives origin destruction, row growth and verify rollback, restores twice equal to cold (DSV41_TINY)" {
    const root = std.mem.span(std.c.getenv("DSV41_TINY") orelse return error.SkipZigTest);
    const gpa = testing.allocator;
    var t = try Tiny.open(root, "repack", "fixture.safetensors");
    defer t.deinit();
    const a = try t.ids();
    defer gpa.free(a);
    const m = t.m;
    // Turn 2: the first prompt plus a reply and a new question, or the first prompt again.
    const b = try gpa.alloc(u32, a.len + 6);
    defer gpa.free(b);
    @memcpy(b[0..a.len], a);
    @memcpy(b[a.len..], &[_]u32{ 5, 9, 2, 7, 3, 11 });
    for ([_][]const u32{ b, a }) |p| {
        // Turn 1: the prompt, then three decode steps.
        try testing.expectEqual(@as(usize, 0), try resumePrompt(m, a, null));
        _ = mlx.mlx_array_free(try extendAllResumable(m, gpa, a));
        var sn = m.dec_state.?.snap orelse return error.MissingSnapshot;
        m.dec_state.?.snap = null;
        defer sn.deinit(gpa);
        const extra = try gpa.alloc(u32, 192);
        defer gpa.free(extra);
        @memset(extra, 5);
        _ = mlx.mlx_array_free(try extendResumable(m, gpa, extra, null));
        for (m.dec_state.?.layers, sn.layers) |l, saved| {
            if (saved.comp) |r| try testing.expect(l.comp.?.cap > r.cap);
            if (saved.idx_k) |r| try testing.expect(l.idx_k.?.cap > r.cap);
        }
        try armVerify(&m.dec_state.?, m.n_layers);
        _ = mlx.mlx_array_free(try extendAllResumable(m, gpa, &.{ 7, 9, 11 }));
        try rollbackVerify(m, &m.dec_state.?, 1);
        m.dec_state.?.deinit();
        m.dec_state = null;
        try testing.expect(sn.hist.len > 0 and sn.ds.len > 0);
        for (0..3) |fail_at| {
            var failing = testing.FailingAllocator.init(gpa, .{ .fail_index = fail_at });
            try testing.expectError(error.OutOfMemory, stateFromSnapshot(m, failing.allocator(), &sn));
        }
        var restored = try stateFromSnapshot(m, gpa, &sn);
        defer restored.deinit();
        const independent = try logitsHost(m, &restored, p[sn.n..], .last);
        defer gpa.free(independent);
        m.dec_state = try stateFromSnapshot(m, gpa, &sn);
        for ([_]u32{ 5, 9, 13 }) |tok| _ = mlx.mlx_array_free(try extendResumable(m, gpa, &.{tok}, null));
        m.dec_state.?.deinit();
        m.dec_state = try stateFromSnapshot(m, gpa, &sn);
        const n = sn.n;
        try testing.expectEqual(a.len - 1, n);
        const wl = try extendResumable(m, gpa, p[n..], null);
        defer _ = mlx.mlx_array_free(wl);
        const warm = try hostF32(wl);
        defer gpa.free(warm);
        try testing.expectEqualSlices(f32, independent, warm);
        m.dec_state.?.deinit();
        m.dec_state = null;
        try testing.expectEqual(@as(usize, 0), try resumePrompt(m, p, null));
        const cl = try prefill(m, gpa, p, null);
        defer _ = mlx.mlx_array_free(cl);
        const cold = try hostF32(cl);
        defer gpa.free(cold);
        for (cold) |value| try testing.expect(std.math.isFinite(value));
        try testing.expectEqualSlices(f32, cold, warm);
    }
}

test "dsv41 image token: without image rows it is text, as in the reference's text-only forward; resume included (DSV41_TINY)" {
    const root = std.mem.span(std.c.getenv("DSV41_TINY") orelse return error.SkipZigTest);
    const gpa = testing.allocator;
    var t = try Tiny.open(root, "repack", "fixture.safetensors");
    defer t.deinit();
    const a = try t.ids();
    defer gpa.free(a);
    const m = t.m;
    const b = try gpa.alloc(u32, a.len + 3);
    defer gpa.free(b);
    @memcpy(b[0..a.len], a);
    @memcpy(b[a.len..], &[_]u32{ 5, 9, 2 });
    // The logits with no image token, then with a prompt id named the image token.
    var want: ?[]f32 = null;
    defer if (want) |w| gpa.free(w);
    for ([_]u32{ 0, a[1] }) |img| {
        m.cfg.image_token_id = img;
        if (m.dec_state) |*st| {
            if (st.snap) |*sn| sn.deinit(gpa);
            st.snap = null;
        }
        try testing.expectEqual(@as(usize, 0), try resumePrompt(m, a, null));
        _ = mlx.mlx_array_free(try prefill(m, gpa, a, null));
        const n = try resumePrompt(m, b, null);
        try testing.expectEqual(a.len - 1, n);
        const l = try extendResumable(m, gpa, b[n..], null);
        defer _ = mlx.mlx_array_free(l);
        const got = try hostF32(l);
        if (want) |w| {
            defer gpa.free(got);
            try testing.expectEqualSlices(f32, w, got);
        } else want = got;
    }
}

test "dsv41 lead: a wide prompt chunk nothing read ahead sends its first rows ahead, and what is left still replays" {
    try testing.expectEqual(@as(usize, 0), leadRows(LEAD_MIN - 1, false));
    try testing.expectEqual(@as(usize, 2048), leadRows(LEAD_MIN, false));
    try testing.expectEqual(@as(usize, 3840), leadRows(8064, false));
    try testing.expectEqual(@as(usize, 0), leadRows(8064, true));
    // The rest keeps a window to replay and the rows a replaying chunk skips.
    try testing.expect(LEAD_MIN - leadRows(LEAD_MIN, false) >= 128 + CED_MIN_SKIP);
}

/// Whether `cuts` (pass widths, in order) are a pass plan for `rows` rows under the widest pass `max`: they cover the
/// rows, none is empty or wider than `max`, there are the fewest that fit, and the narrowest is at least half the widest.
fn passCutsOk(cuts: []const usize, rows: usize, max: usize) bool {
    var sum: usize = 0;
    var lo: usize = std.math.maxInt(usize);
    var hi: usize = 0;
    for (cuts) |c| {
        if (c == 0 or c > max) return false;
        sum += c;
        lo = @min(lo, c);
        hi = @max(hi, c);
    }
    if (sum != rows or cuts.len != (rows + max - 1) / max) return false;
    return 2 * lo >= hi;
}

/// The engine's chunk loop over `rows` rows at the constant width `chunk` (`nextChunkEnd` without checkpoints: a tail
/// under `TAIL_MERGE_MAX` rides the chunk before it), into `out`.
fn passLoop(rows: usize, chunk: usize, out: *std.ArrayList(usize)) !void {
    const merge = @import("../../sdk/bases/run.zig").TAIL_MERGE_MAX;
    out.clearRetainingCapacity();
    var pos: usize = 0;
    while (pos < rows) {
        var end = @min(pos + chunk, rows);
        if (end < rows and rows - end < merge) end = rows;
        try out.append(testing.allocator, end - pos);
        pos = end;
    }
}

test "dsv41 pass size: any prompt length gets the fewest near-equal passes no wider than the widest pass; a planted cut of full passes and a short tail fails" {
    var cuts: std.ArrayList(usize) = .empty;
    defer cuts.deinit(testing.allocator);
    // The widths a load pins: the old cap, a pass of whole spans past it, a wide box's, and odd ones.
    for ([_]usize{ 8192, 8960, 17664, 32768, 81920 }) |max| {
        var rows: usize = 1;
        while (rows <= 200_000) : (rows += if (rows < 70_000) 1 else 997) {
            const c = passRows(rows, max);
            try passLoop(rows, c, &cuts);
            if (!passCutsOk(cuts.items, rows, max)) {
                std.debug.print("rows {d} max {d}: chunk {d} cuts {any}\n", .{ rows, max, c, cuts.items });
                return error.TestUnexpectedResult;
            }
        }
    }
    // A narrow pass (a load whose memory pinned the ladder's floor) still covers every row in no more than the fewest
    // passes; the engine's tail merge may widen the last but one by under `TAIL_MERGE_MAX`, as it does off the plan.
    const merge = @import("../../sdk/bases/run.zig").TAIL_MERGE_MAX;
    for ([_]usize{ 1, 7, 256, 512, 1000, 4096 }) |max| for (1..9000) |rows| {
        try passLoop(rows, passRows(rows, max), &cuts);
        var sum: usize = 0;
        for (cuts.items) |c| {
            try testing.expect(c > 0 and c < max + merge);
            sum += c;
        }
        try testing.expectEqual(rows, sum);
        try testing.expect(cuts.items.len <= (rows + max - 1) / max);
    };
    // Whole spans where they keep the count, the plan a function of the length and the pass alone.
    try testing.expectEqual(@as(usize, 17_638), passRows(17_638, 17_664));
    try testing.expectEqual(@as(usize, 8_960), passRows(17_638, 8_960));
    try testing.expectEqual(@as(usize, 5_888), passRows(17_638, 8_192));
    try testing.expectEqual(@as(usize, 81_920), passRows(0, 81_920));
    // Planted: the old cut (full 8192-row passes and the rest) fails the plan, as the served 17,638 rows show.
    try passLoop(17_638, 8192, &cuts);
    try testing.expectEqualSlices(usize, &.{ 8192, 8192, 1254 }, cuts.items);
    try testing.expect(!passCutsOk(cuts.items, 17_638, 8192));
}

test "dsv41 CED split:the decoder starts at the last KV source when everything after it reads its ratio-1 rows" {
    var c: Config = .{ .model_type = "deepseek_v41", .num_hidden_layers = 40, .sliding_window = 128 };
    for (0..40) |l| c.dsv4_compress_ratios[l] = if (l < 2) 0 else if (l < 20) 2 else 1;
    c.dsv41_kv_sources = (1 << 2) | (1 << 8) | (1 << 14) | (1 << 20);
    c.dsv41_engram_layers[0..2].* = .{ 1, 14 };
    c.dsv41_n_engram_layers = 2;
    c.dsv4_dspark_target_layers[0..3].* = .{ 37, 38, 39 };
    c.dsv4_n_dspark_target_layers = 3;
    try testing.expectEqual(@as(?usize, 20), cedSplit(&c));
    // A DSpark target, an Engram layer, a pooling layer or no window: no split.
    c.dsv4_dspark_target_layers[0] = 19;
    try testing.expectEqual(@as(?usize, null), cedSplit(&c));
    c.dsv4_dspark_target_layers[0] = 37;
    c.dsv41_engram_layers[1] = 20;
    try testing.expectEqual(@as(?usize, null), cedSplit(&c));
    c.dsv41_engram_layers[1] = 14;
    c.dsv4_compress_ratios[30] = 2;
    try testing.expectEqual(@as(?usize, null), cedSplit(&c));
    c.dsv4_compress_ratios[30] = 1;
    c.has_sliding_window = false;
    try testing.expectEqual(@as(?usize, null), cedSplit(&c));
    // The tiny fixture's layout.
    var t: Config = .{ .model_type = "deepseek_v41", .num_hidden_layers = 8, .sliding_window = 8 };
    t.dsv4_compress_ratios[0..8].* = .{ 0, 0, 2, 2, 2, 1, 1, 1 };
    t.dsv41_kv_sources = (1 << 2) | (1 << 5);
    t.dsv41_engram_layers[0..2].* = .{ 1, 2 };
    t.dsv41_n_engram_layers = 2;
    try testing.expectEqual(@as(?usize, 5), cedSplit(&t));
}

/// `m`'s last-row logits for `ids` fed in `chunks` to a fresh state, then one row per decode token of `next`,
/// `[1 + next.len, V]`; with `tr`, the forward's trace.
fn cedArm(m: *Dsv41Model, ids: []const u32, chunks: []const usize, next: []const u32, tr: ?*Trace) ![]f32 {
    const gpa = testing.allocator;
    var st = try initState(m, gpa);
    defer st.deinit();
    m.trace = tr;
    defer m.trace = null;
    var out: std.ArrayList(f32) = .empty;
    defer out.deinit(gpa);
    var lo: usize = 0;
    for (chunks) |n| {
        const row = try logitsHost(m, &st, ids[lo .. lo + n], .last);
        defer gpa.free(row);
        lo += n;
        if (lo == ids.len) try out.appendSlice(gpa, row);
    }
    try testing.expectEqual(ids.len, lo);
    for (next) |tok| {
        const row = try logitsHost(m, &st, &.{tok}, .last);
        defer gpa.free(row);
        try out.appendSlice(gpa, row);
    }
    return out.toOwnedSlice(gpa);
}

fn traceLastRow(tr: *const Trace, name: []const u8) ![]f32 {
    for (tr.items.items) |it| {
        if (!std.mem.eql(u8, it.name, name)) continue;
        const all = try hostF32(it.arr);
        defer testing.allocator.free(all);
        const width = all.len / dim(it.arr, 0);
        return testing.allocator.dupe(f32, all[all.len - width ..]);
    }
    return error.MissingTrace;
}

test "dsv41 CED: a wide chunk replays its last window through the decoder, the same whatever the chunking before it; the kill switch keeps the full forward (DSV41_TINY)" {
    const root = std.mem.span(std.c.getenv("DSV41_TINY") orelse return error.SkipZigTest);
    const gpa = testing.allocator;
    var t = try Tiny.open(root, "repack", "fixture.safetensors");
    defer t.deinit();
    const m = t.m;
    const split = m.ced_split orelse return error.TestUnexpectedResult;
    const w: usize = m.cfg.sliding_window;
    var st0 = try initState(m, gpa);
    defer st0.deinit();
    try testing.expectEqual(@as(?usize, null), cedTail(m, &st0, w + CED_MIN_SKIP - 1, .last));
    try testing.expectEqual(@as(?usize, w), cedTail(m, &st0, w + CED_MIN_SKIP, .last));
    try testing.expectEqual(@as(?usize, null), cedTail(m, &st0, w + CED_MIN_SKIP, .all));
    m.ced_min_skip = w; // a chunk of 2 windows replays
    const ids = try t.ids();
    defer gpa.free(ids);
    const N = ids.len;
    const V = m.vocab;
    const next = [_]u32{ 5, 9, 13 };
    defer {
        _ = setenv("MLX_SERVE_DSV41_CED", "1", 1);
        ced_env = null;
    }

    // The full forward, and the chunk replayed as one piece; traced once each.
    var tr: [2]Trace = .{ .{ .gpa = gpa }, .{ .gpa = gpa } };
    defer for (&tr) |*x| x.deinit();
    var plain: [2][]f32 = .{ &.{}, &.{} };
    defer for (plain) |p| gpa.free(p);
    for (0..2) |ced| {
        _ = setenv("MLX_SERVE_DSV41_CED", if (ced == 1) "1" else "0", 1);
        ced_env = null;
        plain[ced] = try cedArm(m, ids, &.{N}, &next, null);
        gpa.free(try cedArm(m, ids, &.{N}, &next, &tr[ced]));
    }
    const full = plain[0];
    const one = plain[1];
    try testing.expectEqual(@as(u64, 2), m.ced_stats.chunks);
    try testing.expectEqual(@as(u64, 2 * (N - w)), m.ced_stats.skipped);
    for (one) |v| try testing.expect(std.math.isFinite(v));

    // Bar: the first decoder layer's last row is the full forward's (its window is whole); later layers read truncated tails.
    var name: [32]u8 = undefined;
    const attn_name = try std.fmt.bufPrint(&name, "attn_{d}", .{split});
    const a_full = try traceLastRow(&tr[0], attn_name);
    defer gpa.free(a_full);
    const a_ced = try traceLastRow(&tr[1], attn_name);
    defer gpa.free(a_ced);
    var peak: f64 = 0;
    var worst: f64 = 0;
    for (a_full, a_ced) |a, b| {
        peak = @max(peak, @abs(@as(f64, a)));
        worst = @max(worst, @abs(@as(f64, a) - b));
    }
    std.debug.print("{s} last row: CED vs full max err {e:.2}\n", .{ attn_name, worst / peak });
    try testing.expect(worst / peak < 1e-4);
    for (0..1 + next.len) |r| {
        var dot: f64 = 0;
        var gg: f64 = 0;
        var ww: f64 = 0;
        for (one[r * V ..][0..V], full[r * V ..][0..V]) |a, b| {
            dot += @as(f64, a) * b;
            gg += @as(f64, a) * a;
            ww += @as(f64, b) * b;
        }
        const cos = dot / @sqrt(gg * ww);
        std.debug.print("CED vs full forward, row {d}: cos {d:.5}\n", .{ r, cos });
        try testing.expect(cos > 0.99);
    }

    // Bar: chunking before the replaying chunk, and a short last chunk, leave the same logits.
    const chunked = try cedArm(m, ids, &.{ 13, 17, N - 30 }, &next, null);
    defer gpa.free(chunked);
    try expectRowsClose("CED chunking 13/17/rest", chunked, one, V);
    try testing.expectEqual(@as(u64, 4), m.ced_stats.chunks);
    const short_a = try cedArm(m, ids, &.{ N - 10, 10 }, &next, null);
    defer gpa.free(short_a);
    const short_b = try cedArm(m, ids, &.{ 20, N - 30, 10 }, &next, null);
    defer gpa.free(short_b);
    try expectRowsClose("CED short last chunk", short_b, short_a, V);
    try testing.expectEqual(@as(u64, 7), m.ced_stats.chunks);

    // Several spans per tail.
    m.span = 4;
    const spanned = try cedArm(m, ids, &.{N}, &next, null);
    defer gpa.free(spanned);
    m.span = SPAN;
    try expectRowsClose("CED 4-row spans", spanned, one, V);

    // The kill switch: the full forward, nothing replayed.
    _ = setenv("MLX_SERVE_DSV41_CED", "0", 1);
    ced_env = null;
    const off = try cedArm(m, ids, &.{N}, &next, null);
    defer gpa.free(off);
    try testing.expectEqualSlices(f32, full, off);
    try testing.expectEqual(@as(u64, 8), m.ced_stats.chunks);
}

test "dsv41 CED resume: a prompt that extends the last one replays the tail a cold prefill replays, DSpark windows included (DSV41_TINY)" {
    const root = std.mem.span(std.c.getenv("DSV41_TINY") orelse return error.SkipZigTest);
    const gpa = testing.allocator;
    var t = try Tiny.open(root, "repack", "fixture.safetensors");
    defer t.deinit();
    const m = t.m;
    try testing.expect(m.ced_split != null and m.n_mtp > 0);
    m.ced_min_skip = m.cfg.sliding_window;
    const ids = try t.ids();
    defer gpa.free(ids);
    const a = ids[0..40];
    // Turn 2 adds more than a window: its suffix replays on its own.
    const b = try gpa.alloc(u32, a.len + 20);
    defer gpa.free(b);
    @memcpy(b[0..a.len], a);
    for (b[a.len..], 0..) |*v, k| v.* = @intCast((k * 7 + 3) % 90);
    var got: [2][]f32 = undefined;
    var drafted: [2][]f32 = undefined;
    for (0..2) |warm| {
        if (warm == 1) {
            // Turn 1: prompt `a`, then three decode steps.
            try testing.expectEqual(@as(usize, 0), try resumePrompt(m, a, null));
            _ = mlx.mlx_array_free(try prefill(m, gpa, a, null));
            for ([_]u32{ 5, 9, 13 }) |tok| _ = mlx.mlx_array_free(try extendResumable(m, gpa, &.{tok}, null));
        } else if (m.dec_state) |*st| {
            if (st.snap) |*sn| sn.deinit(gpa);
            st.snap = null;
        }
        const n = try resumePrompt(m, b, null);
        try testing.expectEqual(if (warm == 1) a.len - 1 else 0, n);
        const before = m.ced_stats.chunks;
        const l = if (warm == 1) try extendResumable(m, gpa, b[n..], null) else try prefill(m, gpa, b, null);
        defer _ = mlx.mlx_array_free(l);
        try testing.expectEqual(before + 1, m.ced_stats.chunks);
        const d = try extendResumable(m, gpa, &.{7}, null);
        defer _ = mlx.mlx_array_free(d);
        got[warm] = try hostF32(d);
        var dr = try draftRows(m, gpa, &m.dec_state.?, 11, true);
        defer dr.deinit(gpa);
        drafted[warm] = try gpa.dupe(f32, dr.logits);
    }
    defer for (got) |g| gpa.free(g);
    defer for (drafted) |g| gpa.free(g);
    try testing.expectEqualSlices(f32, got[0], got[1]);
    try testing.expectEqualSlices(f32, drafted[0], drafted[1]);
}

test "dsv41 engram: a chunk's rows are read behind the one before it and give the same logits (DSV41_TINY)" {
    const root = std.mem.span(std.c.getenv("DSV41_TINY") orelse return error.SkipZigTest);
    const gpa = testing.allocator;
    var t = try Tiny.open(root, "repack", "fixture.safetensors");
    defer t.deinit();
    const base = try t.ids();
    defer gpa.free(base);
    const m = t.m;
    // Three chunks, each wider than `region_rows`, so every one has a wide chunk to read ahead for.
    const cuts = [_]usize{ region_rows + 1, 2 * (region_rows + 1), 3 * (region_rows + 1) };
    const ids = try gpa.alloc(u32, cuts[2]);
    defer gpa.free(ids);
    for (ids, 0..) |*id, k| id.* = base[k % base.len];
    var logits: [2][]f32 = undefined;
    for (&logits, 0..) |*out, ahead| {
        _ = try resumePrompt(m, ids, null);
        if (ahead == 0) { // the prompt is unknown: every chunk reads its own rows
            m.gpa.free(m.prompt);
            m.prompt = &.{};
        }
        var lo: usize = 0;
        for (cuts, 0..) |hi, c| {
            const l = if (c == 0) try prefill(m, gpa, ids[lo..hi], null) else try extendResumable(m, gpa, ids[lo..hi], null);
            defer _ = mlx.mlx_array_free(l);
            if (c + 1 == cuts.len) out.* = try hostF32(l);
            // After a chunk, the next one's rows are coming; after the last, nothing.
            try testing.expectEqual(ahead == 1 and c + 1 < cuts.len, m.ahead != null);
            if (m.ahead) |a| try testing.expect(a.covers(hi, @min(cuts[c + 1] - hi, hi - lo)));
            lo = hi;
        }
    }
    defer for (logits) |l| gpa.free(l);
    try testing.expectEqualSlices(f32, logits[0], logits[1]);
}

test "dsv41 init: every weight the model reads is evaluated before a region traces it (DSV41_TINY)" {
    const root = std.mem.span(std.c.getenv("DSV41_TINY") orelse return error.SkipZigTest);
    const gpa = testing.allocator;
    var t = try Tiny.open(root, "pipe", "fixture.safetensors");
    defer t.deinit();
    var xs: std.ArrayList(A) = .empty;
    defer xs.deinit(gpa);
    for (t.m.layers) |ly| try collectArrays(gpa, &xs, ly);
    try collectArrays(gpa, &xs, .{ t.m.embed, t.m.head, t.m.norm, t.m.dspark });
    for (t.m.engrams) |e| try collectArrays(gpa, &xs, .{ e.wkv, e.qk });
    try testing.expect(xs.items.len > 100);
    for (xs.items) |x| {
        var avail = false;
        try mlx.check(mlx._mlx_array_is_available(&avail, x));
        try testing.expect(avail);
    }
}

test "dsv41 per-expert packs: banks stacked at load serve as the stacked pack, the per-expert copies dropped (DSV41_TINY)" {
    const root = std.mem.span(std.c.getenv("DSV41_TINY") orelse return error.SkipZigTest);
    const gpa = testing.allocator;
    var t = try Tiny.open(root, "pipe", "fixture.safetensors");
    defer t.deinit();
    const ids = try t.ids();
    defer gpa.free(ids);
    const sl = try prefill(t.m, gpa, ids, null);
    defer _ = mlx.mlx_array_free(sl);
    const stacked = try hostF32(sl);
    defer gpa.free(stacked);

    // The same pack under TensorFold's names: one tensor per expert and projection.
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir = try std.fmt.allocPrint(gpa, "{s}/pipe", .{root});
    defer gpa.free(dir);
    var w = try loadPack(io, gpa, dir, false);
    defer w.deinit();
    var banks: std.ArrayList([]const u8) = .empty;
    defer banks.deinit(gpa);
    var it = w.map.keyIterator();
    while (it.next()) |k| if (std.mem.indexOf(u8, k.*, ".ffn.experts.") != null and std.mem.indexOf(u8, k.*, "_proj.") != null) try banks.append(gpa, k.*);
    const s = mlx.gpuStream();
    for (banks.items) |key| {
        const at = std.mem.indexOf(u8, key, ".ffn.experts.").? + ".ffn.experts.".len;
        const proj = key[at..std.mem.indexOfScalarPos(u8, key, at, '.').?];
        const short = if (std.mem.eql(u8, proj, "gate_proj")) "w1" else if (std.mem.eql(u8, proj, "up_proj")) "w3" else "w2";
        const x = w.get(key).?;
        const sh = [_]c_int{ ci(dim(x, 1)), ci(dim(x, 2)) };
        for (0..dim(x, 0)) |e| {
            var part = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(part);
            try mlx.check(mlx.mlx_slice(&part, x, &[_]c_int{ ci(e), 0, 0 }, 3, &[_]c_int{ ci(e + 1), sh[0], sh[1] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            var flat = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_reshape(&flat, part, &sh, 2, s));
            try mlx.check(mlx.mlx_array_eval(flat));
            const name = try std.fmt.allocPrint(gpa, "{s}{d}.{s}{s}", .{ key[0..at], e, short, key[at + proj.len ..] });
            try w.map.put(name, flat);
        }
    }
    for (banks.items) |key| w.remove(key);

    const m = try init(gpa, &t.cfg, &w, s, .{ .act = .float32, .dspark = true, .pack_dir = t.dir });
    defer m.deinit();
    const pl = try prefill(m, gpa, ids, null);
    defer _ = mlx.mlx_array_free(pl);
    const per_expert = try hostF32(pl);
    defer gpa.free(per_expert);
    try testing.expectEqualSlices(f32, stacked, per_expert);
    try testing.expect(w.get("layers.0.ffn.experts.0.w1.weight") == null);
    try testing.expect(w.get("layers.0.ffn.experts.1.w2.scales") == null);
}

test "dsv41 oMLX layouts: each linear's mode, bits and group come off its own geometry" {
    const s = mlx.gpuStream();
    const Case = struct { w: []const c_int, sc: []const c_int, fp: bool, in: u32, bits: u32, group: u32, mode: params.QuantMode };
    // Jundot oQ3e: 3-bit experts, 6-bit wo_b, the Engram projection in mxfp8, the DSpark experts in mxfp4.
    const cases = [_]Case{
        .{ .w = &.{ 384, 2304, 480 }, .sc = &.{ 384, 2304, 80 }, .fp = false, .in = 5120, .bits = 3, .group = 64, .mode = .affine },
        .{ .w = &.{ 5120, 1536 }, .sc = &.{ 5120, 128 }, .fp = false, .in = 8192, .bits = 6, .group = 64, .mode = .affine },
        .{ .w = &.{ 25600, 1536 }, .sc = &.{ 25600, 192 }, .fp = true, .in = 6144, .bits = 8, .group = 32, .mode = .mxfp8 },
        .{ .w = &.{ 128, 2304, 640 }, .sc = &.{ 128, 2304, 160 }, .fp = true, .in = 5120, .bits = 4, .group = 32, .mode = .mxfp4 },
    };
    for (cases) |c| {
        var w = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w);
        try mlx.check(mlx.mlx_zeros(&w, c.w.ptr, c.w.len, .uint32, s));
        var sc = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sc);
        try mlx.check(mlx.mlx_zeros(&sc, c.sc.ptr, c.sc.len, if (c.fp) .uint8 else .bfloat16, s));
        const qp = params.quantParamsFromGeometry(w, sc, !c.fp, c.in).?;
        try testing.expectEqual(c.bits, qp.bits);
        try testing.expectEqual(c.group, qp.group_size);
        try testing.expectEqual(c.mode, qp.mode);
    }
}

test "dsv41 bill: a tensor's copy in a shard the index does not name for it is not held" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const shards = [_][2][]const u8{
        .{ "a.safetensors", "{\"language_model.x\":{\"dtype\":\"U8\",\"shape\":[16],\"data_offsets\":[0,16]},\"language_model.y\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[16,20]}}" },
        .{ "b.safetensors", "{\"language_model.x\":{\"dtype\":\"U8\",\"shape\":[8],\"data_offsets\":[0,8]}}" },
    };
    for (shards) |sh| {
        var buf: [512]u8 = @splat(0);
        std.mem.writeInt(u64, buf[0..8], sh[1].len, .little);
        @memcpy(buf[8..][0..sh[1].len], sh[1]);
        try tmp.dir.writeFile(io, .{ .sub_path = sh[0], .data = buf[0 .. 8 + sh[1].len + 20] });
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"language_model.x\":\"b.safetensors\",\"language_model.y\":\"a.safetensors\"}}" });
    var pbuf: [1024]u8 = undefined;
    const dir = pbuf[0..try tmp.dir.realPath(io, &pbuf)];
    try testing.expectEqual(@as(u64, 16), try droppedBytes(testing.allocator, dir, true, false));
}

test "dsv41 rows: growth keeps every appended row" {
    const s = mlx.gpuStream();
    var r: Rows = .{ .width = 4, .dtype = .float32 };
    defer r.deinit();
    var want: [300 * 4]f32 = undefined;
    for (&want, 0..) |*v, i| v.* = @floatFromInt(i);
    var at: usize = 0;
    // Chunks past the 64-row start and every quarter's growth after it.
    for ([_]usize{ 50, 40, 70, 90, 50 }) |n| {
        const x = mlx.mlx_array_new_data(want[at * 4 ..].ptr, &[_]c_int{ ci(n), 4 }, 2, .float32);
        defer _ = mlx.mlx_array_free(x);
        try r.append(x, s);
        at += n;
    }
    const v = try r.view(at, s);
    defer _ = mlx.mlx_array_free(v);
    const got = try hostF32(v);
    defer testing.allocator.free(got);
    try testing.expectEqualSlices(f32, want[0 .. at * 4], got);
}

test "dsv41 pair: DSpark on the host drafts what the whole model drafts, rollbacks included (DSV41_TINY)" {
    const root = std.mem.span(std.c.getenv("DSV41_TINY") orelse return error.SkipZigTest);
    const gpa = testing.allocator;
    var t = try Tiny.open(root, "repack", "fixture.safetensors");
    defer t.deinit();
    // The fixture's only Engram-free worker run (5..8) holds its DSpark targets; move them below
    // it, for the whole model and the pair alike.
    var c = t.cfg;
    c.dsv4_dspark_target_layers[0..3].* = .{ 2, 3, 4 };
    const pair: Pair = .{ .lo = 5, .hi = 8, .worker = false };
    try testing.expect(dsparkWanted(&c, pair, null));
    // A load moves what it repacks (DSpark experts, fused gate/up) out of its weight map: each model loads its own.
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir = try std.fmt.allocPrint(gpa, "{s}/repack", .{root});
    defer gpa.free(dir);
    var w_whole = try loadPack(io, gpa, dir, false);
    defer w_whole.deinit();
    var w_host = try loadPack(io, gpa, dir, false);
    defer w_host.deinit();
    const whole = try init(gpa, &c, &w_whole, mlx.gpuStream(), .{ .act = .float32, .dspark = true, .pack_dir = t.dir });
    defer whole.deinit();
    try testing.expect(whole.n_mtp > 0);
    const host = try init(gpa, &c, &w_host, mlx.gpuStream(), .{ .act = .float32, .dspark = true, .pair = pair, .pack_dir = t.dir });
    defer host.deinit();
    var wp = pair;
    wp.worker = true;
    var w_worker = try loadPack(io, gpa, dir, false);
    defer w_worker.deinit();
    const worker = try init(gpa, &c, &w_worker, mlx.gpuStream(), .{ .act = .float32, .pair = wp });
    defer worker.deinit();
    const Xchg = struct {
        var w: *Dsv41Model = undefined;
        fn call(x: A, pre: A, p0: usize, snap: bool, verify: bool) anyerror![2]A {
            return workerStep(w, testing.allocator, x, pre, p0, snap, verify);
        }
    };
    Xchg.w = worker;
    clusterHooks().pair_exchange = &Xchg.call;
    defer clusterHooks().pair_exchange = null;

    const ids = try t.ids();
    defer gpa.free(ids);
    const prompt = ids[0..32];
    const N = 24;
    var emitted: [2][N + 16]u32 = undefined;
    var partial: usize = 0;
    var after: [2]u32 = undefined;
    for ([_]*Dsv41Model{ whole, host }, 0..) |m, which| {
        var st = try initState(m, gpa);
        defer st.deinit();
        const first = try logitsHost(m, &st, prompt, .last);
        var tok = argmaxRow(first);
        gpa.free(first);
        var got: usize = 0;
        while (got < N) {
            var r = try dsparkRound(m, gpa, &st, tok, N - got - 1);
            defer r.deinit(gpa);
            @memcpy(emitted[which][got .. got + r.tokens.len], r.tokens);
            got += r.tokens.len;
            if (r.accepted < m.ds_block and got < N) partial += 1;
            tok = r.next_token;
        }
        after[which] = tok;
    }
    try testing.expectEqualSlices(u32, emitted[0][0..N], emitted[1][0..N]);
    try testing.expectEqual(after[0], after[1]);
    try testing.expect(partial > 0); // the worker rolled back with the host
}

test "dsv41 pair cuts: valid only where no layer past the cut reads what a layer below it made" {
    var c: Config = .{ .model_type = "deepseek_v41", .num_hidden_layers = 8 };
    c.dsv4_compress_ratios[0..8].* = .{ 0, 0, 2, 2, 2, 1, 1, 1 };
    c.dsv41_kv_sources = (1 << 2) | (1 << 5);
    c.dsv41_index_sources = (1 << 2) | (1 << 5) | (1 << 7);
    c.dsv41_candidate_source = 5;
    c.dsv41_engram_layers[0..2].* = .{ 1, 2 };
    c.dsv41_n_engram_layers = 2;
    for (0..9) |x| try testing.expectEqual(x == 0 or x == 1 or x == 2 or x == 5 or x == 8, pairCutOk(&c, x));
    // The worker's share of 40% of memory is 3.2 layers: the run within it, holding no Engram layer.
    try testing.expectEqual([2]usize{ 5, 8 }, pairRange(&c, 60, 40).?);
}

test "dsv41 pair: a host and a worker split at a valid cut give the unsplit model's logits, resume included (DSV41_TINY)" {
    const root = std.mem.span(std.c.getenv("DSV41_TINY") orelse return error.SkipZigTest);
    const gpa = testing.allocator;
    var t = try Tiny.open(root, "repack", "fixture.safetensors");
    defer t.deinit();
    // A load moves what it repacks out of its weight map: each model loads its own.
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir = try std.fmt.allocPrint(gpa, "{s}/repack", .{root});
    defer gpa.free(dir);
    var w_host = try loadPack(io, gpa, dir, false);
    defer w_host.deinit();
    var w_worker = try loadPack(io, gpa, dir, false);
    defer w_worker.deinit();
    const host = try init(gpa, &t.cfg, &w_host, mlx.gpuStream(), .{ .act = .float32, .pair = .{ .lo = 5, .hi = 8, .worker = false }, .pack_dir = t.dir });
    defer host.deinit();
    const worker = try init(gpa, &t.cfg, &w_worker, mlx.gpuStream(), .{ .act = .float32, .pair = .{ .lo = 5, .hi = 8, .worker = true } });
    defer worker.deinit();
    const Xchg = struct {
        var w: *Dsv41Model = undefined;
        fn call(x: A, pre: A, p0: usize, snap: bool, verify: bool) anyerror![2]A {
            return workerStep(w, testing.allocator, x, pre, p0, snap, verify);
        }
    };
    Xchg.w = worker;
    clusterHooks().pair_exchange = &Xchg.call;
    defer clusterHooks().pair_exchange = null;
    // Several spans per chunk on both sides.
    for ([_]*Dsv41Model{ t.m, host, worker }) |m| m.span = 4;

    const a = try t.ids();
    defer gpa.free(a);
    const b = try gpa.alloc(u32, a.len + 6);
    defer gpa.free(b);
    @memcpy(b[0..a.len], a);
    @memcpy(b[a.len..], &[_]u32{ 5, 9, 2, 7, 3, 11 });
    // Turn 1 (prefill + three decode steps), then turn 2 resumed from the snapshot.
    var got: [2][]f32 = undefined;
    for ([_]*Dsv41Model{ t.m, host }, 0..) |m, which| {
        _ = try resumePrompt(m, a, null);
        _ = mlx.mlx_array_free(try prefill(m, gpa, a, null));
        for ([_]u32{ 5, 9, 13 }) |tok| _ = mlx.mlx_array_free(try extendResumable(m, gpa, &.{tok}, null));
        const n = try resumePrompt(m, b, null);
        try testing.expectEqual(a.len - 1, n);
        const l = try extendResumable(m, gpa, b[n..], null);
        defer _ = mlx.mlx_array_free(l);
        got[which] = try hostF32(l);
    }
    defer for (got) |g| gpa.free(g);
    try expectRowsClose("pair vs whole", got[1], got[0], t.cfg.vocab_size);
}

test "dsv41 tensor parallel: two ranks sum a bf16 part as it is, a wider part at decode width wider" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    var m: Dsv41Model = undefined;
    m.tp = .{ .rank = 0, .size = 2 };
    m.tp_sum = .auto;
    m.act = .bfloat16;
    const Seen = struct {
        var dt: mlx.mlx_dtype = .int8;
        fn sum(x: A) anyerror!A {
            dt = mlx.mlx_array_dtype(x);
            var out = mlx.mlx_array_new();
            _ = mlx.mlx_array_set(&out, x);
            return out;
        }
    };
    clusterHooks().tp_sum = &Seen.sum;
    defer clusterHooks().tp_sum = null;
    var sc = Scope.init(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| {
        const y = try tpSum(&sc, &m, try sc.zeros(&.{ 2, 64 }, dt));
        try testing.expectEqual(dt, Seen.dt);
        try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(y));
    }
    // Past two ranks every part sums in the activation dtype (JACCL accumulates in f32, one rounding); rank 0's
    // plan can say f32, which widens every part at decode width.
    m.tp = .{ .rank = 0, .size = 4 };
    for ([_]TpSumMode{ .auto, .f32 }) |mode| for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| {
        m.tp_sum = mode;
        const y = try tpSum(&sc, &m, try sc.zeros(&.{ 2, 64 }, dt));
        try testing.expectEqual(if (mode == .f32) mlx.mlx_dtype.float32 else mlx.mlx_dtype.bfloat16, Seen.dt);
        try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(y));
    };
}

test "dsv41 tp sum: unset is auto, a known mode passes, an unknown one refuses the load" {
    try testing.expectEqual(TpSumMode.auto, try tpSumFrom(null));
    try testing.expectEqual(TpSumMode.bf16, try tpSumFrom("bf16"));
    try testing.expectEqual(TpSumMode.f32, try tpSumFrom("f32"));
    try testing.expectError(error.DsvTpSumUnknown, tpSumFrom("off"));
    try testing.expectError(error.DsvTpSumUnknown, tpSumFrom("fp32"));
}

test "dsv41 head: the 8-bit head is the default, MLX_SERVE_DSV41_HEAD8=0 keeps the head as the pack ships it" {
    try testing.expect(head8From(null));
    try testing.expect(head8From("1"));
    try testing.expect(!head8From("0"));
}

test "dsv41 vocab head: each tensor rank takes ceil(vocab / size) rows, the last rank what remains" {
    // The release's 129280 rows: a quarter each at four ranks; at three the last part is two rows short.
    const q = vocabRange(129280, 3, 4);
    try testing.expectEqual([3]usize{ 96960, 129280, 32320 }, [3]usize{ q.lo, q.hi, q.rows });
    const t3 = vocabRange(129280, 2, 3);
    try testing.expectEqual([3]usize{ 86188, 129280, 43094 }, [3]usize{ t3.lo, t3.hi, t3.rows });
}

/// A model shell holding only what the LM head reads, its head loaded from its own weights map as `init` loads it.
const HeadShell = struct {
    m: Dsv41Model,
    w: Weights,

    fn init(sh: *HeadShell, head: A, norm: A, q8: bool) !void {
        sh.w = Weights.init(testing.allocator);
        var o = mlx.mlx_array_new();
        _ = mlx.mlx_array_set(&o, head);
        try sh.w.put("head.weight", o);
        sh.m = undefined;
        sh.m.gpa = testing.allocator;
        sh.m.s = mlx.gpuStream();
        sh.m.vocab = dim(head, 0);
        sh.m.owned = .empty;
        sh.m.cfg = .{};
        sh.m.cfg.rms_norm_eps = 1e-6;
        sh.m.norm = norm;
        sh.m.head_part = null;
        sh.m.quant = null;
        sh.m.head = try getLin(&sh.m, &sh.w, dim(head, 1), "head", .{});
        if (q8) sh.m.head = try quantizeLin(&sh.m, &sh.w, sh.m.head, 8, 64);
    }

    fn deinit(sh: *HeadShell) void {
        for (sh.m.owned.items) |x| _ = mlx.mlx_array_free(x);
        sh.m.owned.deinit(testing.allocator);
        sh.w.deinit();
    }
};

/// N(mean, sd) bf16 of `shape` from seed `seed`, evaluated (the scope frees it).
fn bfRandom(sc: *Scope, seed: u64, shape: []const c_int, mean: f32, sd: f32) !A {
    var k = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_random_key(&k, seed));
    _ = try sc.keep(k);
    var o = mlx.mlx_array_new();
    const r = try sc.res(mlx.mlx_random_normal(&o, shape.ptr, shape.len, .bfloat16, mean, sd, k, sc.s), &o);
    try mlx.check(mlx.mlx_array_eval(r));
    return r;
}

test "dsv41 vocab head: every rank's rows of the head, gathered, give the whole head's logits bit for bit, dense and 8-bit" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = testing.allocator;
    // Uneven at 2, 3 and 4 ranks, so the last rank's part is padded every time.
    const V: usize = 1027;
    const D: usize = 256;
    var sc = Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    const dense = try bfRandom(&sc, 7, &.{ ci(V), ci(D) }, 0, 0.05);
    const norm = try bfRandom(&sc, 8, &.{ci(D)}, 1, 0.1);
    const hs = try bfRandom(&sc, 9, &.{ 6, ci(D) }, 0, 1);
    // The all-gather: every rank's part stacked on axis 0, the calling rank's own in its slot.
    const Gather = struct {
        var parts: [4]A = undefined;
        var n: usize = 0;
        var rank: usize = 0;
        fn gather(x: A) anyerror!A {
            var xs = parts;
            xs[rank] = x;
            const vec = mlx.mlx_vector_array_new_data(&xs, n);
            defer _ = mlx.mlx_vector_array_free(vec);
            var o = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_concatenate_axis(&o, vec, 0, mlx.gpuStream()));
            return o;
        }
    };
    clusterHooks().tp_gather = &Gather.gather;
    defer clusterHooks().tp_gather = null;
    for ([_]bool{ false, true }) |q8| {
        var whole: HeadShell = undefined;
        try whole.init(dense, norm, q8);
        defer whole.deinit();
        for ([_]usize{ 2, 3, 4 }) |n| {
            // Rank 0 cuts views of its whole head (quantized first, as `init` does); a worker cuts the dense rows and
            // quantizes only those.
            var ranks: [4]HeadShell = undefined;
            var made: usize = 0;
            defer for (ranks[0..made]) |*r| r.deinit();
            for (ranks[0..n], 0..) |*r, i| {
                try r.init(dense, norm, q8 and i == 0);
                made += 1;
                r.m.head_part = try headPart(&r.m, &r.w, r.m.head, .{ .rank = @intCast(i), .size = @intCast(n) }, i == 0, q8);
                if (i != 0) r.m.head = .{ .w = none };
                try testing.expectEqual(q8, r.m.head_part.?.lin.s.ctx != null);
            }
            Gather.n = n;
            for ([_]usize{ 1, 6 }) |L| {
                const h = try sc.slice(hs, 0, 0, L);
                const want = try hostF32(try headLogits(&sc, &whole.m, h, false));
                defer gpa.free(want);
                try testing.expectEqual(L * V, want.len);
                for (ranks[0..n], 0..) |*r, i| {
                    Gather.parts[i] = try vocabPart(&sc, &r.m.head_part.?, try sc.rms(h, norm, whole.m.cfg.rms_norm_eps));
                    // The gather carries the head's bf16 output: the f32 logits are only its widening.
                    try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(Gather.parts[i]));
                }
                for (ranks[0..n], 0..) |*r, i| {
                    Gather.rank = i;
                    const got = try hostF32(try headLogits(&sc, &r.m, h, false));
                    defer gpa.free(got);
                    try testing.expectEqualSlices(f32, want, got);
                }
            }
        }
    }
}

test "dsv41 clampedSwiglu: the SDK clamped SwiGLU in f32 gives the bytes the plugin's own chain recorded" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    var sc = Scope.init(std.testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, 0x5A17));
    var n = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(n);
    try mlx.check(mlx.mlx_random_normal(&n, &[_]c_int{ 2, 64, 96 }, 3, .float32, 0.0, 12.0, key, sc.s));
    const gu = try sc.astype(n, .bfloat16);
    var g = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g);
    var u = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(u);
    try mlx.check(mlx.mlx_take_axis(&g, gu, try sc.i(0), 0, sc.s));
    try mlx.check(mlx.mlx_take_axis(&u, gu, try sc.i(1), 0, sc.s));
    for ([_]f32{ 10, 0 }, [_]u64{ 0xbe27feb4140c40b5, 0x9944cdebb7f0adc7 }) |limit, want| {
        const got = try sc.astype(try clampedSwiglu(&sc, g, u, limit), .bfloat16);
        try mlx.check(mlx.mlx_array_eval(got));
        const gb = @as([*]const u8, @ptrCast(mlx.mlx_array_data_bfloat16(got).?))[0 .. 2 * 64 * 96];
        try std.testing.expectEqual(want, std.hash.Wyhash.hash(0, gb));
    }
}

pub fn testConfig(io: std.Io, dir: []const u8) !Config {
    return @import("../../sdk/testing/pack_config.zig").packConfig(@import("config.zig"), io, dir);
}

test "dsv41 prefill quality: the prompt pass's next-token distributions against an f32-attention reference (DSV41_KLD)" {
    // DSV41_KLD = a pack dir, DSV41_KLD_WINDOWS = token windows (u32 count, then u32 length + ids each). Each window runs
    // as one full forward (every row's logits) twice: the reference (the f32 attention chain, `attnWideF32`) and the
    // shipped path; per row the shipped path's KL divergence from the reference, and argmax agreement.
    const dir = std.mem.span(std.c.getenv("DSV41_KLD") orelse return error.SkipZigTest);
    const path = std.mem.span(std.c.getenv("DSV41_KLD_WINDOWS") orelse return error.SkipZigTest);
    const gpa = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 << 20));
    defer gpa.free(raw);
    const cfg = try testConfig(io, dir);
    var w = try loadPack(io, gpa, dir, false);
    defer w.deinit();
    const m = try init(gpa, &cfg, &w, mlx.gpuStream(), .{ .pack_dir = dir, .head_8bit = true });
    defer m.deinit();
    const gather = m.attn_gather;
    const f16_at = m.attn_f16;
    defer {
        m.attn_gather = gather;
        m.attn_f16 = f16_at;
    }
    const n_win = std.mem.readInt(u32, raw[0..4], .little);
    var off: usize = 4;
    var kld_sum: f64 = 0;
    var kld_max: f64 = 0;
    var agree: usize = 0;
    var rows: usize = 0;
    for (0..n_win) |wi| {
        const len = std.mem.readInt(u32, raw[off..][0..4], .little);
        off += 4;
        const ids = try gpa.alloc(u32, len);
        defer gpa.free(ids);
        for (ids, 0..) |*t, i| t.* = std.mem.readInt(u32, raw[off + 4 * i ..][0..4], .little);
        off += 4 * len;
        var arms: [2]A = .{ none, none };
        defer for (arms) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        for (&arms, 0..) |*o, arm| {
            m.attn_gather = if (arm == 0) null else gather;
            m.attn_f16 = arm != 0 and f16_at;
            var st = try initState(m, gpa);
            defer st.deinit();
            o.* = try extend(m, gpa, &st, ids, .all);
            try mlx.check(mlx.mlx_array_eval(o.*));
            _ = mlx.mlx_clear_cache();
        }
        var sc = Scope.init(gpa, m.s);
        defer sc.deinit();
        var lp: [2]A = undefined;
        var am: [2]A = undefined;
        for (arms, &lp, &am) |a, *o, *x| {
            var lse = mlx.mlx_array_new();
            o.* = try sc.sub(a, try sc.res(mlx.mlx_logsumexp_axis(&lse, a, -1, true, sc.s), &lse));
            var r = mlx.mlx_array_new();
            x.* = try sc.res(mlx.mlx_argmax_axis(&r, a, -1, false, sc.s), &r);
        }
        const kld = try hostF32(try sc.sum(try sc.mul(try sc.op1(mlx.mlx_exp, lp[0]), try sc.sub(lp[0], lp[1])), -1, false));
        defer gpa.free(kld);
        const same = try hostF32(try sc.astype(try sc.op2(mlx.mlx_equal, am[0], am[1]), .float32));
        defer gpa.free(same);
        var wsum: f64 = 0;
        for (kld, same) |v, a| {
            wsum += v;
            kld_max = @max(kld_max, v);
            agree += @intFromFloat(a);
        }
        kld_sum += wsum;
        rows += len;
        std.debug.print("[dsv41-kld] window {d}: mean KLD {e:.3}\n", .{ wi, wsum / @as(f64, @floatFromInt(kld.len)) });
    }
    std.debug.print("[dsv41-kld] {d} rows, mean KLD {e:.4}, max {e:.3}, top-1 agreement {d:.3}%\n", .{ rows, kld_sum / @as(f64, @floatFromInt(rows)), kld_max, 100.0 * @as(f64, @floatFromInt(agree)) / @as(f64, @floatFromInt(rows)) });
}

test "dsv41 tp: a tensor split refuses streamed experts by name before it reads a weight" {
    const cfg: Config = .{ .model_type = "deepseek_v41", .num_hidden_layers = 8 };
    var w = Weights.init(std.testing.allocator);
    defer w.deinit();
    try std.testing.expectError(error.Dsv41TpStreamedExperts, init(std.testing.allocator, &cfg, &w, mlx.gpuStream(), .{ .tp = .{ .rank = 0, .size = 2 }, .streamed_experts = true }));
}

test "dsv41 heads region: a run takes it only where every span's gather serves, so no span leaves its rows stale" {
    const c: Config = .{ .model_type = "deepseek_v41", .num_hidden_layers = 40, .sliding_window = 128, .num_attention_heads = 64, .head_dim = 512, .dsv4_o_groups = 8, .dsv4_index_topk = 512 };
    // From p0 = 0 every span's picks (128, 256, ... at ratio 2) are a multiple of 64.
    try std.testing.expect(runGathers(&c, 2, 0, 256, 4));
    // A second turn from 300: spans 0 and 1 read 278 and 406 picks, which the gather declines.
    try std.testing.expect(!runGathers(&c, 2, 300, 256, 4));
    // A 512-token turn at 100: both spans decline (178 and 306 picks), so the region was never written.
    try std.testing.expect(!runGathers(&c, 2, 100, 256, 2));
    // Past the cap every span reads 512 picks, wherever the call starts; a layer with no compressed rows reads none.
    try std.testing.expect(runGathers(&c, 2, 1100, 256, 4) and runGathers(&c, 0, 300, 256, 4));
    try std.testing.expectEqual(@as(usize, 278), picksAt(2, 512, 556));
}

test "dsv41 pair: a layer split refuses an MLX pack's streamed experts by name before it reads a weight" {
    const cfg: Config = .{ .model_type = "deepseek_v41", .num_hidden_layers = 8 };
    var w = Weights.init(std.testing.allocator);
    defer w.deinit();
    try std.testing.expectError(error.Dsv41PairStreamedExperts, init(std.testing.allocator, &cfg, &w, mlx.gpuStream(), .{ .pair = .{ .lo = 4, .hi = 8, .worker = false }, .streamed_experts = true }));
}

test "deepseek_v41 engram room: the file cache a load leaves behind does not keep the tables on disk" {
    if (comptime !builtin.os.tag.isDarwin()) return error.SkipZigTest;
    defer system.reading_override = null;
    const total = system.getTotalMemBytes();
    const t10 = total / 10;
    // The weights in (60%), the pack's file pages cached (30%): the tables (10%) fit beside the weights alone.
    system.reading_override = system.plantVm(total, 16384, .{ .wired = 6 * t10, .anonymous = 0, .compressor = 0, .purgeable = 0, .file = 3 * t10 });
    try std.testing.expect(engramRoom(t10));
    // The same memory as anonymous pages is in use: no room.
    system.reading_override = system.plantVm(total, 16384, .{ .wired = 6 * t10, .anonymous = 3 * t10, .compressor = 0, .purgeable = 0, .file = 0 });
    try std.testing.expect(!engramRoom(t10));
}

/// A run of 16 spans' Engram inputs at the release's shapes: wkv mxfp8 [25600, 6144], streams [256, 4, 5120] bf16,
/// rows [256, 6144] bf16, qk [4, 5120] f32 (caller frees through `sc`).
const EngramRunCase = struct {
    e: EngramLayer,
    xs: [16]A,
    rows: [16]A,

    fn init(sc: *Scope, fx: *dkern.fixture.Fixture) !EngramRunCase {
        var c: EngramRunCase = undefined;
        const w = try sc.keep(try fx.normal(&.{ 25600, 6144 }, .bfloat16, 0, 1.0 / @sqrt(6144.0)));
        const q = try dkern.fixture.quantize(w, 32, 8, "mxfp8");
        for (q) |a| if (a.ctx != null) {
            _ = try sc.keep(a);
        };
        c.e = .{ .layer = 1, .wkv = .{ .w = q[0], .s = q[1], .qp = .{ .bits = 8, .group_size = 32, .mode = .mxfp8 } }, .qk = try sc.keep(try fx.normal(&.{ 4, 5120 }, .float32, 1, 0.1)), .table = undefined };
        for (&c.xs, &c.rows) |*x, *r| {
            x.* = try sc.keep(try fx.normal(&.{ 256, 4, 5120 }, .bfloat16, 0, 1));
            r.* = try sc.keep(try fx.normal(&.{ 256, 6144 }, .bfloat16, 0, 1));
        }
        return c;
    }
};

fn wordsOf(xs: []const A) ![]u8 {
    var all: std.ArrayList(u8) = .empty;
    errdefer all.deinit(std.testing.allocator);
    for (xs) |x| {
        var c = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(c);
        try mlx.check(mlx.mlx_contiguous(&c, x, false, mlx.gpuStream()));
        try mlx.check(mlx.mlx_array_eval(c));
        const p = mlx.mlx_array_data_uint8(c) orelse return error.NoData;
        try all.appendSlice(std.testing.allocator, p[0 .. mlx.mlx_array_size(c) * mlx.mlx_array_itemsize(c)]);
    }
    return all.toOwnedSlice(std.testing.allocator);
}

test "dsv41 pf engram pass: a run of 16 spans' wkv in one call and each span's gate on its slice are the span-by-span engramApply's words at the release's shapes; rows handed to the wrong span fail" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const fx = try dkern.fixture.Fixture.init(gpa, .{ .lo = 2, .hi = 3, .ctx = 0 });
    defer fx.deinit();
    // The served resident path: mxfp8 linears stay on MLX's quantized matmul at every width (`fuse.mxfp8_qmm`).
    const saved = fusion.ps().mxfp8_qmm;
    defer fusion.ps().mxfp8_qmm = saved;
    fusion.ps().mxfp8_qmm = true;
    var sc = Scope.init(gpa, fx.m.s);
    defer sc.deinit();
    const c = try EngramRunCase.init(&sc, fx);
    var want: [16]A = undefined;
    for (&want, c.xs, c.rows) |*o, x, r| o.* = try engramApply(&sc, fx.m, &c.e, x, r);
    var got: [16]A = undefined;
    try engramRun(&sc, fx.m, &c.e, &c.xs, &c.rows, &got);
    const ww = try wordsOf(&want);
    defer gpa.free(ww);
    const gw = try wordsOf(&got);
    defer gpa.free(gw);
    try std.testing.expectEqualSlices(u8, ww, gw);
    // The planted bug: spans 3 and 4's rows swapped.
    var bad_rows = c.rows;
    std.mem.swap(A, &bad_rows[3], &bad_rows[4]);
    var bad: [16]A = undefined;
    try engramRun(&sc, fx.m, &c.e, &c.xs, &bad_rows, &bad);
    const bw = try wordsOf(&bad);
    defer gpa.free(bw);
    try std.testing.expect(!std.mem.eql(u8, ww, bw));
}

/// `n` (at most 4) copies of a run's Engram writes, as one `engramRun` (or span by span, `replaced`), all evaluated at
/// once.
const EngramRunBench = struct {
    m: *const Dsv41Model,
    c: *const EngramRunCase,
    n: usize,
    replaced: bool,
    pub fn build(b: @This(), sc: *Scope) ![64]A {
        var outs: [64]A = @splat(none);
        for (0..b.n) |i| {
            const o = outs[16 * i ..][0..16];
            if (b.replaced) {
                for (o, b.c.xs, b.c.rows) |*y, x, r| y.* = try engramApply(sc, b.m, &b.c.e, x, r);
            } else try engramRun(sc, b.m, &b.c.e, &b.c.xs, &b.c.rows, o);
        }
        return outs;
    }
};

test "dsv41 pf engram pass: ubench, a 4096-row run's wkv and gates against 16 span-by-span calls" {
    if (!dkern.ubenchOn() or !mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const fx = try dkern.fixture.Fixture.init(gpa, .{ .lo = 2, .hi = 3, .ctx = 0 });
    defer fx.deinit();
    // The served resident path: mxfp8 linears stay on MLX's quantized matmul at every width (`fuse.mxfp8_qmm`).
    const saved = fusion.ps().mxfp8_qmm;
    defer fusion.ps().mxfp8_qmm = saved;
    fusion.ps().mxfp8_qmm = true;
    var sc = Scope.init(gpa, fx.m.s);
    defer sc.deinit();
    const c = try EngramRunCase.init(&sc, fx);
    var b: EngramRunBench = .{ .m = fx.m, .c = &c, .n = 4, .replaced = false };
    const us = try dkern.idx_score.evalTotalUs(gpa, fx.m.s, b) / 4;
    b.replaced = true;
    const chain = try dkern.idx_score.evalTotalUs(gpa, fx.m.s, b) / 4;
    const flop: f64 = 2.0 * 4096 * 25600 * 6144;
    std.debug.print("[pf-ubench] engram pass 4096 rows: {d:.0} us ({d:.1} TFLOPS of wkv, {d:.0}% of the 120 TFLOPS floor {d:.0} us), span by span {d:.0} us ({d:.1} TFLOPS)\n", .{ us, flop / us / 1e6, 100 * flop / 120e6 / us, flop / 120e6, chain, flop / chain / 1e6 });
}

/// `n` copies (`.spans`: one) of a layer's compressor projection over `x` (`MLX_SERVE_DSV41_PF_COMP_BF16`'s `ubench`):
/// `.spans`, today's TF32 chain a 256-row span (`compProj`); `.whole`, that chain once over every row; `.bf16`, the
/// bf16-MMA launch over every row at `tile` (the fused kv and gate rows). Or the router's logits (`.router_*`).
const CompBench = struct {
    const Arm = enum { spans, whole, bf16, router_f32, router_bf16 };
    m: *Dsv41Model,
    li: usize,
    x: A,
    /// The router's weight at the release's 384 experts (the fixture's layers hold fewer).
    gw: A,
    arm: Arm,
    tile: ggemm.Tile = ggemm.bf16_tile,
    n: usize,
    pub fn build(b: @This(), sc: *Scope) ![64]A {
        var outs: [64]A = @splat(none);
        const cw = &b.m.layers[b.li].comp.?;
        const rows = dim(b.x, 0);
        for (0..b.n) |i| switch (b.arm) {
            // One copy: each of the (at most 64) spans' outputs its own slot, as the layer leaves them.
            .spans => for (outs[0..@min(64, rows / 256)], 0..) |*y, k| {
                y.* = try compProj(sc, b.m, b.li, cw, try sc.slice(b.x, 0, 256 * k, 256 * (k + 1)));
            },
            .whole => outs[i] = try compProj(sc, b.m, b.li, cw, b.x),
            // A resident pack's fused kv and gate rows: one launch.
            .bf16 => outs[i] = try sc.keep((try ggemm.bf16F32At(sc.s, b.x, cw.wkv.w, true, b.tile, .blocked)).?),
            .router_f32 => outs[i] = try sc.keep((try ggemm.router(sc.s, b.x, b.gw, true)).?),
            .router_bf16 => outs[i] = try sc.keep((try ggemm.bf16F32At(sc.s, b.x, b.gw, true, b.tile, .single)).?),
        };
        return outs;
    }
};

/// The router's top-6 and the MoE's route pack as dependent chains (`decode.chainUs`): today's against
/// MLX_SERVE_DSV41_PF_ROUTE_PACK's, each step held behind the last one's output as the profile's FIFO runs them.
const RouteBench = struct {
    const Arm = enum { route_today, route_pack, pack_today, pack_fast };
    sc: *Scope,
    m: *Dsv41Model,
    ly: *const Layer,
    logits: A,
    flat: A,
    wf: A,
    arm: Arm,
    last: A = none,

    fn after(b: *RouteBench, x: A) !A {
        if (b.last.ctx == null) return x;
        const iv = mlx.mlx_vector_array_new_data(&[_]A{x}, 1);
        defer _ = mlx.mlx_vector_array_free(iv);
        const dv = mlx.mlx_vector_array_new_data(&[_]A{b.last}, 1);
        defer _ = mlx.mlx_vector_array_free(dv);
        var ov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov);
        try mlx.check(mlx.mlx_depends(&ov, iv, dv));
        var o = mlx.mlx_array_new();
        return b.sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
    }

    pub fn step(b: *RouteBench, i: usize) !A {
        if (i == 0) b.last = none;
        const k = b.ly.top_k;
        const experts = dim(b.ly.gate_w, 0);
        b.last = switch (b.arm) {
            .route_today, .route_pack => (try routeFrom(b.sc, b.m, b.ly, try b.after(b.logits), none)).wts,
            .pack_today => (try pfroute.pack(b.sc, try b.after(b.flat), b.wf, k, experts)).?.w,
            .pack_fast => (try pfroute.packFast(b.sc, try b.after(b.flat), b.wf, k, experts, false)).?.w,
        };
        return b.last;
    }
};

test "dsv41 pf comp and router bf16: ubench, a layer's compressor projection and router logits over 16,384 rows, the bf16-MMA launch against today's (MLX_SERVE_DSV41_PF_COMP_BF16, MLX_SERVE_DSV41_PF_ROUTER_BF16)" {
    if (!dkern.ubenchOn() or !mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const fx = try dkern.fixture.Fixture.init(gpa, .{ .lo = 2, .hi = 3, .ctx = 0 });
    defer fx.deinit();
    var sc = Scope.init(gpa, fx.m.s);
    defer sc.deinit();
    const ly = fx.layer(2);
    try std.testing.expect(ly.ratio > 1 and ly.comp != null and ly.comp.?.wgate == null and mlx.mlx_array_dtype(ly.comp.?.wkv.w) == .bfloat16 and mlx.mlx_array_dtype(ly.gate_w) == .bfloat16);
    const rows: usize = 16_384;
    const K: usize = fx.m.cfg.hidden_size;
    const x = try sc.keep(try fx.normal(&.{ ci(rows), ci(K) }, .bfloat16, 0, 1));
    try evalAll(&.{x});
    const E: usize = 384;
    const gw = try sc.keep(try fx.normal(&.{ ci(E), ci(K) }, .bfloat16, 0, 1.0 / @sqrt(@as(f32, @floatFromInt(K)))));
    try evalAll(&.{gw});
    var b: CompBench = .{ .m = fx.m, .li = 2, .x = x, .gw = gw, .arm = .spans, .n = 1 };
    const comp_flop: f64 = 2.0 * @as(f64, @floatFromInt(rows * K * 2 * fx.m.cfg.head_dim));
    const router_flop: f64 = 2.0 * @as(f64, @floatFromInt(rows * K * E));
    inline for (.{ CompBench.Arm.spans, .whole, .router_f32 }) |arm| {
        b.arm = arm;
        const us = try dkern.idx_score.evalTotalUs(gpa, fx.m.s, b);
        const flop = if (arm == .router_f32) router_flop else comp_flop;
        std.debug.print("[pf-ubench] {s} today ({d} rows): {d:.0} us ({d:.1} TFLOPS, floor {d:.0} us at 120)\n", .{ @tagName(arm), rows, us, flop / us / 1e6, flop / 120e6 });
    }
    const tiles = [_]ggemm.Tile{ ggemm.bf16_tile, ggemm.tile, .{ .bm = 64, .bn = 128, .bk = 512, .wm = 2, .wn = 4, .swz = 1 }, .{ .bm = 64, .bn = 128, .bk = 512, .wm = 2, .wn = 4, .swz = 2 }, .{ .bm = 64, .bn = 128, .bk = 1024, .wm = 2, .wn = 4, .swz = 2 }, .{ .bm = 128, .bn = 128, .bk = 512, .wm = 4, .wn = 4, .swz = 2 }, .{ .bm = 64, .bn = 128, .bk = 256, .wm = 2, .wn = 4, .swz = 2 }, .{ .bm = 32, .bn = 128, .bk = 512, .wm = 1, .wn = 4, .swz = 2 }, .{ .bm = 32, .bn = 384, .bk = 256, .wm = 1, .wn = 6, .swz = 1 }, .{ .bm = 64, .bn = 192, .bk = 512, .wm = 2, .wn = 6, .swz = 1 } };
    for (tiles) |t| {
        b.tile = t;
        inline for (.{ CompBench.Arm.bf16, .router_bf16 }) |arm| {
            b.arm = arm;
            const us = try dkern.idx_score.evalTotalUs(gpa, fx.m.s, b);
            const flop = if (arm == .router_bf16) router_flop else comp_flop;
            std.debug.print("[pf-ubench] {s} tile bm {d} bn {d} bk {d} wm {d} wn {d} swz {d}: {d:.0} us ({d:.1} TFLOPS)\n", .{ @tagName(arm), t.bm, t.bn, t.bk, t.wm, t.wn, t.swz, us, flop / us / 1e6 });
        }
    }
    // The router's top-6 and the route pack at a 17,638-row pass (the profile's p01) and the 128-row replay, 384
    // experts: today's against MLX_SERVE_DSV41_PF_ROUTE_PACK's. Floors: the top-6 reads the f32 logits (27 MB at
    // 17,638 rows, 25 us at 1.065 TB/s); the scan reads its histograms twice and writes the offsets (1.9 MB, 2 us).
    var ly2 = ly.*;
    ly2.gate_w = gw;
    ly2.gate_bias = try sc.keep(try fx.normal(&.{ 1, ci(E) }, .float32, 0, 0.3));
    ly2.top_k = 6;
    // NVFP4's per-expert down scale, as the served pack routes with it (`routeScaled`).
    ly2.experts.scale[2] = try sc.astype(try sc.keep(try fx.normal(&.{ci(E)}, .float32, 1, 0.1)), .bfloat16);
    for ([_]usize{ 17_638, 128 }) |L| {
        const logits = try sc.keep(try fx.normal(&.{ ci(L), ci(E) }, .float32, 0, 2.5));
        const r = try routeFrom(&sc, fx.m, &ly2, logits, none);
        const flat = try sc.reshape(try sc.astype(r.idx, .uint32), &.{ci(L * 6)});
        const wf = try sc.reshape(r.wts, &.{ci(L * 6)});
        try evalAll(&.{ logits, flat, wf });
        var rb: RouteBench = .{ .sc = &sc, .m = fx.m, .ly = &ly2, .logits = logits, .flat = flat, .wf = wf, .arm = .route_today };
        inline for (.{ RouteBench.Arm.route_today, .route_pack, .pack_today, .pack_fast }) |arm| {
            const sw = env.override(.MLX_SERVE_DSV41_PF_ROUTE_PACK, if (arm == .route_pack) "1" else "0");
            defer sw.restore();
            rb.arm = arm;
            const us = try dkern.chainUs(&rb, 40);
            std.debug.print("[pf-ubench] {s} ({d} rows, {d} experts, top-6): {d:.1} us a call\n", .{ @tagName(arm), L, E, us });
        }
    }
}

test "dsv41 pf rms_rows (PF_RMS_ROWS): the query latent's rms read in place in q_kv's output is MLX's rms of its contiguous copy word for word, at the release's 1,280 of 1,792 and at other widths and row counts; a planted eps (1 for 1e-6) differs" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const on = env.override(.MLX_SERVE_DSV41_PF_RMS_ROWS, "1");
    defer on.restore();
    const cases = [_][3]usize{ .{ 17639, 1792, 1280 }, .{ 4096, 1792, 1280 }, .{ 100, 1792, 1280 }, .{ 777, 1000, 999 }, .{ 64, 512, 512 }, .{ 300, 4100, 4096 } };
    for (cases) |cs| {
        var sc = Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        const L, const W, const n = cs;
        var key = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(key);
        try mlx.check(mlx.mlx_random_key(&key, @intCast(L + n)));
        var y = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_random_normal(&y, &[_]c_int{ ci(L), ci(W) }, 2, .bfloat16, 0, 3, key, sc.s));
        _ = try sc.keep(y);
        var wk = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wk);
        try mlx.check(mlx.mlx_random_key(&wk, 99));
        var w = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_random_normal(&w, &[_]c_int{ci(n)}, 1, .bfloat16, 1, 0.2, wk, sc.s));
        _ = try sc.keep(w);
        const x = try sc.slice(y, -1, 0, n);
        const got = (try rmsRows(&sc, x, w, 1e-6)) orelse return error.RmsRowsDeclined;
        const want = try sc.rms(x, w, 1e-6);
        const planted = (try rmsRows(&sc, x, w, 1.0)) orelse return error.RmsRowsDeclined;
        try evalAll(&.{ got, want, planted });
        const nb = L * n * 2;
        const gb = (mlx.mlx_array_data_uint8(got) orelse return error.NoData)[0..nb];
        const wb = (mlx.mlx_array_data_uint8(want) orelse return error.NoData)[0..nb];
        const pb = (mlx.mlx_array_data_uint8(planted) orelse return error.NoData)[0..nb];
        var diff: usize = 0;
        var i: usize = 0;
        while (i < nb) : (i += 2) {
            if (gb[i] != wb[i] or gb[i + 1] != wb[i + 1]) diff += 1;
        }
        std.debug.print("[rms_rows] {d} rows of {d} in {d}: {d} words differ from MLX's rms\n", .{ L, n, W, diff });
        try std.testing.expectEqual(@as(usize, 0), diff);
        try std.testing.expect(!std.mem.eql(u8, pb, wb));
    }
}

test "dsv41 draft vocabulary: a file's ids parse ascending and unique, and the reorder puts them first" {
    const a = std.testing.allocator;
    const ids = try parseDraftVocab(a, "7 3,\n3\t0 11\n", 12);
    defer a.free(ids);
    try std.testing.expectEqualSlices(i32, &.{ 0, 3, 7, 11 }, ids);
    try std.testing.expectError(error.Dsv41DraftVocabRange, parseDraftVocab(a, "1 12", 12));
    try std.testing.expectError(error.Dsv41DraftVocabSyntax, parseDraftVocab(a, "1 x", 12));
    var to: [12]i32 = undefined;
    var perm: [12]i32 = undefined;
    draftOrder(ids, &to, &perm);
    // The vocabulary's ids take rows 0..k in order, the rest follow in order, and `perm` undoes `to`.
    try std.testing.expectEqualSlices(i32, &.{ 0, 3, 7, 11, 1, 2, 4, 5, 6, 8, 9, 10 }, &perm);
    for (to, 0..) |r, v| try std.testing.expectEqual(@as(i32, @intCast(v)), perm[@intCast(r)]);
    // A planted reorder that skips the vocabulary's first id loses it.
    var bad = perm;
    std.mem.swap(i32, &bad[0], &bad[4]);
    try std.testing.expect(bad[@intCast(to[0])] != 0);
    // A vocabulary in any order (the file's ids, then a prompt's): its ids in its order, the rest after them ascending.
    var to2: [12]i32 = undefined;
    var perm2: [12]i32 = undefined;
    draftOrderOf(&.{ 3, 7, 1, 10 }, &to2, &perm2);
    try std.testing.expectEqualSlices(i32, &.{ 3, 7, 1, 10, 0, 2, 4, 5, 6, 8, 9, 11 }, &perm2);
    for (to2, 0..) |r, v| try std.testing.expectEqual(@as(i32, @intCast(v)), perm2[@intCast(r)]);
}

test "dsv41 draft vocabulary: the chain over a vocabulary's rows picks, scores and biases as the whole chain with every other id's logit at -inf" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend()) return error.SkipZigTest;
    const a = std.testing.allocator;
    const s = mlx.gpuStream();
    // R 256 takes the fused chain (`markov.chain`), R 64 the op chain.
    inline for (.{ 256, 64 }) |R| {
        var sc = Scope.init(a, s);
        defer sc.deinit();
        const B = 5;
        const V = 8192;
        const D = 512;
        const rnd = struct {
            fn normal(c: *Scope, k: A, shape: []const c_int, dt: mlx.mlx_dtype, sd: f32) !A {
                var o = mlx.mlx_array_new();
                return c.res(mlx.mlx_random_normal(&o, shape.ptr, shape.len, dt, 0, sd, k, c.s), &o);
            }
        };
        var keys: [5]A = undefined;
        for (&keys, 0..) |*k, j| {
            var o = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_random_key(&o, @intCast(100 + j)));
            k.* = try sc.keep(o);
        }
        const lg = try rnd.normal(&sc, keys[0], &.{ B, V }, .float32, 2);
        const emb = try rnd.normal(&sc, keys[1], &.{ V, R }, .bfloat16, 0.5);
        const mh = try rnd.normal(&sc, keys[2], &.{ V, R }, .bfloat16, 0.5);
        const hout = try rnd.normal(&sc, keys[3], &.{ B, D }, .bfloat16, 1);
        // bf16 values in f32: the fused chain's confidence logit (`plan.exact16`).
        const cw = try sc.astype(try sc.astype(try rnd.normal(&sc, keys[4], &.{ 1, D + R }, .float32, 0.05), .bfloat16), .float32);
        // Every fourth id outside the vocabulary (a quarter of them: k stays a multiple of 4, the fused chain's), t1 = 1
        // one of them.
        var ids: std.ArrayList(i32) = .empty;
        defer ids.deinit(a);
        for (0..V) |v| if (v % 4 != 1) try ids.append(a, @intCast(v));
        const K = ids.items.len;
        const to = try a.alloc(i32, V);
        defer a.free(to);
        const perm = try a.alloc(i32, V);
        defer a.free(perm);
        draftOrder(ids.items, to, perm);
        const idx = try sc.ints(ids.items, &.{ci(K)});
        const mask = try a.alloc(i32, V);
        defer a.free(mask);
        for (mask, 0..) |*x, v| x.* = if (v % 4 != 1) 1 else 0;
        const in_set = try sc.astype(try sc.ints(mask, &.{ci(V)}), .bool_);
        const masked = try sc.where(in_set, lg, try sc.f(-std.math.inf(f32)));
        const lin_none: Lin = .{ .w = none };
        const whole: DsparkW = .{ .main_proj = lin_none, .main_norm = none, .norm = none, .markov_embed = emb, .markov_head = mh, .conf = cw };
        var sub = whole;
        sub.draft = .{ .head = lin_none, .k = K, .ids = idx, .to_draft = try sc.ints(to, &.{ci(V)}), .markov_embed = try sc.take(emb, try sc.ints(perm, &.{ci(V)}), 0), .markov_head = try sc.take(mh, idx, 0) };
        const t1 = try sc.ints(&.{1}, &.{1});
        const want = try draftChain(&sc, &whole, null, .bfloat16, masked, hout, t1, B, true, true, null);
        const got = try draftChain(&sc, &sub, draftSetOf(&sub, null), .bfloat16, try sc.take(lg, idx, 1), hout, t1, B, true, true, null);
        // The same ids as a file's then a prompt's (every id = 2 mod 4 moved to the end): a request's vocabulary.
        var list: std.ArrayList(i32) = .empty;
        defer list.deinit(a);
        for (ids.items) |v| if (@mod(v, 4) != 2) try list.append(a, v);
        for (ids.items) |v| if (@mod(v, 4) == 2) try list.append(a, v);
        const to3 = try a.alloc(i32, V);
        defer a.free(to3);
        const perm3 = try a.alloc(i32, V);
        defer a.free(perm3);
        draftOrderOf(list.items, to3, perm3);
        const lidx = try sc.ints(list.items, &.{ci(K)});
        const req: DraftSet = .{ .k = K, .ids = lidx, .to_draft = try sc.ints(to3, &.{ci(V)}), .emb = try sc.take(emb, try sc.ints(perm3, &.{ci(V)}), 0), .mh = try sc.take(mh, lidx, 0) };
        const got_req = try draftChain(&sc, &sub, req, .bfloat16, try sc.take(lg, lidx, 1), hout, t1, B, true, true, null);
        // A planted vocabulary order (a draft token read as its id, not through `ids`) drafts other ids.
        var planted = draftSetOf(&sub, null).?;
        planted.ids = try sc.arange(0, K);
        const bad = try draftChain(&sc, &sub, planted, .bfloat16, try sc.take(lg, idx, 1), hout, t1, B, true, false, null);
        // Sampled (`MLX_SERVE_DSV41_DRAFT_SAMPLE`): the vocabulary's draw reads the first k columns of the uniforms; the
        // whole chain, given those columns at its ids (any value past them: their rows are -inf), draws the same tokens,
        // and the widened rows give the same q (softmax(rows / T): 0 past the vocabulary).
        var ukey = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ukey);
        try mlx.check(mlx.mlx_random_key(&ukey, 77));
        var uo = mlx.mlx_array_new();
        const u = try sc.res(mlx.mlx_random_uniform(&uo, try sc.f(0.05), try sc.f(0.95), &[_]c_int{ B, V }, 2, .float32, ukey, sc.s), &uo);
        const half = try sc.broadcast(try sc.f(0.5), &.{ B, 1 });
        const u_whole = try rowMajor(&sc, try sc.take(try sc.concat(&.{ try sc.slice(u, 1, 0, K), half }, 1), try sc.op2(mlx.mlx_minimum, try sc.ints(to, &.{ci(V)}), try sc.i(@intCast(K))), 1));
        const it = try sc.keep(mlx.mlx_array_new_data(&[_]f32{1.25}, &[_]c_int{1}, 1, .float32));
        const want_s = try draftChain(&sc, &whole, null, .bfloat16, masked, hout, t1, B, true, true, .{ .u = u_whole, .inv_t = it });
        const got_s = try draftChain(&sc, &sub, draftSetOf(&sub, null), .bfloat16, try sc.take(lg, idx, 1), hout, t1, B, true, true, .{ .u = u, .inv_t = it });
        const q_want = try sc.softmax(try sc.mul(want_s[2], it), -1);
        const q_got = try sc.softmax(try sc.mul(got_s[2], it), -1);
        try evalAll(&(want ++ got ++ got_req ++ bad ++ want_s ++ got_s ++ [_]A{ q_want, q_got }));
        const bytes = struct {
            fn of(x: A) []const u8 {
                return (mlx.mlx_array_data_uint8(x) orelse unreachable)[0 .. mlx.mlx_array_size(x) * mlx.mlx_array_itemsize(x)];
            }
        };
        for (want, got, 0..) |w, g, j| if (!std.mem.eql(u8, bytes.of(w), bytes.of(g))) {
            std.debug.print("[draft vocab] R {d}: output {d} differs ({d} vs {d} bytes)\n", .{ R, j, bytes.of(w).len, bytes.of(g).len });
            if (j == 0) std.debug.print("  want {any}\n  got  {any}\n", .{ (mlx.mlx_array_data_int32(w) orelse return error.NoData)[0..B], (mlx.mlx_array_data_int32(g) orelse return error.NoData)[0..B] });
            if (j == 1) std.debug.print("  want {any}\n  got  {any}\n", .{ (mlx.mlx_array_data_float32(w) orelse return error.NoData)[0..B], (mlx.mlx_array_data_float32(g) orelse return error.NoData)[0..B] });
            if (j == 2) {
                const wf = (mlx.mlx_array_data_float32(w) orelse return error.NoData)[0 .. B * V];
                const gf = (mlx.mlx_array_data_float32(g) orelse return error.NoData)[0 .. B * V];
                var nd: usize = 0;
                for (wf, gf, 0..) |x, y, q| if (@as(u32, @bitCast(x)) != @as(u32, @bitCast(y))) {
                    if (nd < 6) {
                        var at: ?usize = null;
                        for (wf[(q / V) * V ..][0..V], 0..) |z, zi| if (@as(u32, @bitCast(z)) == @as(u32, @bitCast(y))) {
                            at = zi;
                        };
                        std.debug.print("  row {d} id {d}: want {d} got {d} (got's value is want's at id {any})\n", .{ q / V, q % V, x, y, at });
                    }
                    nd += 1;
                };
                std.debug.print("  {d} of {d} values differ\n", .{ nd, B * V });
            }
            return error.TestUnexpectedResult;
        };
        for (want, got_req) |w, g| try std.testing.expectEqualSlices(u8, bytes.of(w), bytes.of(g));
        try std.testing.expect(!std.mem.eql(u8, bytes.of(want[0]), bytes.of(bad[0])));
        try std.testing.expectEqualSlices(u8, bytes.of(want_s[0]), bytes.of(got_s[0]));
        try std.testing.expectEqualSlices(u8, bytes.of(q_want), bytes.of(q_got));
        for ((mlx.mlx_array_data_int32(got_s[0]) orelse return error.NoData)[0..B]) |t| try std.testing.expect(@mod(t, 4) != 1);
        for ((mlx.mlx_array_data_float32(q_got) orelse return error.NoData)[0 .. B * V], 0..) |x, j| if ((j % V) % 4 == 1) try std.testing.expectEqual(@as(f32, 0), x);
        // Every drafted id is the vocabulary's.
        const toks = (mlx.mlx_array_data_int32(got[0]) orelse return error.NoData)[0..B];
        for (toks) |t| try std.testing.expect(@mod(t, 4) != 1);
    }
}

test "dsv41 draft vocabulary: a vocabulary's rows widen to every id, -inf past the vocabulary" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const a = std.testing.allocator;
    var sc = Scope.init(a, mlx.gpuStream());
    defer sc.deinit();
    const ids = [_]i32{ 0, 2, 3, 5 };
    var to: [6]i32 = undefined;
    var perm: [6]i32 = undefined;
    draftOrder(&ids, &to, &perm);
    const vals = [_]f32{ 10, 12, 13, 15, 20, 22, 23, 25 };
    const rows = try sc.keep(mlx.mlx_array_new_data(&vals, &[_]c_int{ 2, 4 }, 2, .float32));
    const dv: DraftSet = .{ .k = 4, .ids = try sc.ints(&ids, &.{4}), .to_draft = try sc.ints(&to, &.{6}), .emb = none, .mh = none };
    const whole = try draftRowsWhole(&sc, dv, rows);
    try evalAll(&.{whole});
    const got = (mlx.mlx_array_data_float32(whole) orelse return error.NoData)[0..12];
    const ninf = -std.math.inf(f32);
    std.debug.print("[draft vocab] widened {any}\n", .{got});
    try std.testing.expectEqualSlices(f32, &.{ 10, ninf, 12, 13, ninf, 15, 20, ninf, 22, 23, ninf, 25 }, got);
}

test "dsv41 draft vocabulary: the env path, else the pack's draft-vocab.txt where it has one, else none" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dbuf: [512]u8 = undefined;
    const dir = dbuf[0..try tmp.dir.realPath(io, &dbuf)];
    var buf: [1024]u8 = undefined;
    const unset = env.override(.MLX_SERVE_DSV41_DRAFT_VOCAB, null);
    defer unset.restore();
    try std.testing.expect(draftVocabPath(&buf, dir) == null);
    try std.testing.expect(draftVocabPath(&buf, null) == null);
    try tmp.dir.writeFile(io, .{ .sub_path = draft_vocab_file, .data = "1 2 3 4\n" });
    const got = draftVocabPath(&buf, dir) orelse return error.TestUnexpectedResult;
    try std.testing.expect(std.mem.endsWith(u8, got, "/" ++ draft_vocab_file));
    try std.testing.expectEqual(@as(?u64, 4), draftVocabCount(got));
    {
        const off = env.override(.MLX_SERVE_DSV41_DRAFT_VOCAB, "0");
        defer off.restore();
        try std.testing.expect(draftVocabPath(&buf, dir) == null);
    }
    {
        const other = env.override(.MLX_SERVE_DSV41_DRAFT_VOCAB, "/elsewhere/ids.txt");
        defer other.restore();
        try std.testing.expectEqualStrings("/elsewhere/ids.txt", draftVocabPath(&buf, dir).?);
    }
}

test "dsv41 draft vocabulary: ids grow to whole buckets with the lowest ids outside them, never past the vocabulary" {
    const a = std.testing.allocator;
    var ids: std.ArrayList(i32) = .empty;
    defer ids.deinit(a);
    try ids.appendSlice(a, &.{ 9, 2, 5 });
    var taken: [12]bool = @splat(false);
    for (ids.items) |v| taken[@intCast(v)] = true;
    try padIds(a, &ids, &taken, 4);
    try std.testing.expectEqualSlices(i32, &.{ 9, 2, 5, 0 }, ids.items);
    try padIds(a, &ids, &taken, 8);
    try std.testing.expectEqualSlices(i32, &.{ 9, 2, 5, 0, 1, 3, 4, 6 }, ids.items);
    // A bucket past the vocabulary stops at every id.
    try padIds(a, &ids, &taken, 64);
    try std.testing.expectEqual(@as(usize, 12), ids.items.len);
}

// One test's state must not reach the next. Each pair runs in every shard ("sharded:"), the leak first, in file order.
var world_comp_bf16_at_start: ?[]u8 = null;
var world_precision_at_start: lev.Precision = .lossless;

test "sharded: dsv41 test world: a test that sets a lever and leaves it (the PF_COMP_BF16 leak), and latches precision lossy" {
    world_precision_at_start = lev.precision();
    env.set(.MLX_SERVE_DSV41_PRECISION, "lossy");
    lev.refresh();
    world_comp_bf16_at_start = if (env.get(.MLX_SERVE_DSV41_PF_COMP_BF16)) |v| try std.heap.page_allocator.dupe(u8, std.mem.span(v)) else null;
    env.set(.MLX_SERVE_DSV41_PF_COMP_BF16, "0");
    _ = cedEnabled();
    fusion.ps().mxfp8_qmm = true;
    sync_rounds.store(3, .monotonic);
}

test "sharded: dsv41 test world: the next test starts from the process's levers and precision, an unlatched CED read, the fuse latch at rest and zero sync rounds" {
    try testing.expectEqual(world_precision_at_start, lev.precision());
    const now = env.get(.MLX_SERVE_DSV41_PF_COMP_BF16);
    if (world_comp_bf16_at_start) |w| try testing.expectEqualStrings(w, std.mem.span(now.?)) else try testing.expect(now == null);
    try testing.expect(ced_env == null);
    try testing.expect(!fusion.ps().mxfp8_qmm);
    try testing.expectEqual(@as(u64, 0), sync_rounds.load(.monotonic));
}
