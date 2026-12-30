//! The dense decoder's attention with its comptime extras (Gemma 3/4, Muse, Spark, and with none of them llama/qwen3):
//! sliding layers reading a block-sized tail of the cache under band masks, layers reading an earlier layer's KV,
//! a parameter-free value norm, K=V layers, and a sigmoid output gate per channel or per head. Batched rows too.
//! copied_from: engines/mlx/forward/dense.zig (`forwardStandardWith`'s attention),
//! engines/mlx/batched/dense.zig (`forwardBatchedDecode`'s attention), sdk/blocks/attention/gates.zig
//! (`attnOutGate`).

const std = @import("std");
const abi = @import("../../../abi/plugin.zig");
const mlx = @import("../../../mlx/ffi.zig");
const ops = @import("../../../mlx/ops.zig");
const block = @import("../block.zig");
const kv = @import("../kv.zig");
const linear = @import("linear.zig");
const slot_reads = @import("slot_reads.zig");
const log = @import("../../util/log.zig");
const qk_rope = @import("qk_rope.zig");
const sliding = @import("sliding.zig");
const attn256 = @import("../../blocks/attention/attn256.zig");
const sdpa = @import("../../blocks/attention/sdpa.zig");
const kvq = @import("../../blocks/attention/kv_quant_attn.zig");
const batched = @import("../../blocks/attention/batched.zig");
const gates = @import("../../blocks/attention/gates.zig");
const qk_norm_rope = @import("../../blocks/rope/qk_norm_rope.zig");
const DenseKVView = @import("../../blocks/attention/kv_view.zig").DenseKVView;
const FUSED_ROWS_MAX_M = @import("../../blocks/linear/fused_rows.zig").FUSED_ROWS_MAX_M;
const rope_scaling = @import("../../config/rope_scaling.zig");

const Array = ops.Array;
const Graph = ops.Graph;
const Ctx = block.Ctx;
const Linear = linear.Linear;
const Joined = linear.Joined;

const perm = [_]c_int{ 0, 2, 1, 3 };
const MAX_SLOTS = slot_reads.MAX_SLOTS;

/// One head geometry and its rotary embedding.
pub const Geo = struct {
    heads: c_int,
    kv_heads: c_int,
    head_dim: c_int,
    scale: f32,
    rope_dims: c_int,
    rope_base: f32,
    rope_scale: f32,
    /// No rotary position on this layer (NoPE).
    nope: bool = false,
    /// A frequency table (llama3 / proportional RoPE) in place of `rope_base`; null = none.
    freqs: Array = .{},
    /// YaRN's factor on q and k after the rotation (`rope_dims == head_dim`); 1 = none.
    mscale: f32 = 1.0,
    /// Dynamic NTK: past the window the base grows with the sequence; null = the static base.
    ntk: ?rope_scaling.Ntk = null,
};

pub const Gate = enum { none, channel, head };

pub const Options = struct {
    /// Layers with a `window` attend only their last `window` keys.
    sliding: bool = false,
    /// Layers with a `kv_source` read that layer's KV and project none of their own.
    kv_sharing: bool = false,
    /// A parameter-free RMS norm on values (`v_norm`, ones) and K=V layers (`k_eq_v`).
    value_norm: bool = false,
    /// `sigmoid(gate(x))` multiplies the attention output before o_proj.
    gate: Gate = .none,
};

/// Whether a step reads its keys through the sliding band: a sliding layer, unless `fit_causal` and a prefill whose
/// keys all fit the window (the band is then plain causal).
pub fn banded(window: u32, fit_causal: bool, wide: bool, total_kv: c_int) bool {
    return window > 0 and !(fit_causal and wide and total_kv <= window);
}

test "decoder attention: a fitting prefill reads causal only where the layer asks for it" {
    try std.testing.expect(!banded(0, false, true, 32));
    try std.testing.expect(banded(1024, false, true, 32));
    try std.testing.expect(!banded(1024, true, true, 32));
    try std.testing.expect(!banded(1024, true, true, 1024));
    try std.testing.expect(banded(1024, true, true, 1025));
    try std.testing.expect(banded(1024, true, false, 32));
}

pub fn DecoderAttention(comptime opts: Options) type {
    return struct {
        pub const kind: block.Kind = .mixer;
        pub const supports_batched_rows = true;
        pub const Weights = struct {
            q: Linear,
            k: Linear = .{},
            v: Linear = .{},
            o: Linear,
            q_norm: Array = .{},
            k_norm: Array = .{},
            /// q|k|v (| gate) joined for one-row steps.
            qkv: Joined = .{},
            geo: Geo,
            /// Keys a sliding layer attends; 0 = every key (a global layer).
            window: u32 = 0,
            /// Rows a sliding layer's cache keeps (>= the widest view); 0 = every row. Batched rows append
            /// through the ring the slot's own prefill opened (`KVCacheEntry.keep`).
            ring: u32 = 0,
            kv_source: ?u32 = null,
            /// A sliding layer whose keys all fit its window prefills as plain causal: the kernel and reduction order
            /// mlx-lm takes for short prompts, which Gemma 4's MoE forward keeps so near-tie routes do not flip.
            fit_causal: bool = false,
            v_norm: Array = .{},
            k_eq_v: bool = false,
            out_gate: Linear = .{},
            /// The model's angle rows for the fused hd-256 decode step; null = built per call.
            angles: ?*qk_rope.AngleCache = null,
            /// Attention heads are tensor-sharded across `Ctx.tp` (`geo.heads`/`geo.kv_heads` hold local counts).
            tp_sharded: bool = false,
        };

        fn shared(w: *const Weights) ?u32 {
            return if (opts.kv_sharing) w.kv_source else null;
        }
        fn windowOf(w: *const Weights) u32 {
            return if (opts.sliding) w.window else 0;
        }

        /// k and v `[N, kv_heads, S, D]` before the cache: normed, roped (k) by `ropeFn`.
        fn ownKv(w: *const Weights, c: *Ctx, n: c_int, own_k: Array, own_v: Array, roped: anytype) ![2]Array {
            const g = c.g;
            const geo = &w.geo;
            const kv_shape = [_]c_int{ n, c.rows, geo.kv_heads, geo.head_dim };
            const k_r = try g.reshape(own_k, &kv_shape);
            const v_r = try g.reshape(own_v, &kv_shape);
            const k_n = if (w.k_norm.ctx != null) try g.rmsNorm(k_r, w.k_norm, c.shared.eps) else k_r;
            const v_n = if (opts.value_norm and w.v_norm.ctx != null) try g.rmsNorm(v_r, w.v_norm, c.shared.eps) else v_r;
            return .{ try roped.apply(g, try g.transpose(k_n, &perm)), try g.transpose(v_n, &perm) };
        }

        pub fn forward(w: *const Weights, c: *Ctx, x: Array) !Array {
            if (c.mode == .batched_rows) return batchedForward(w, c, x);
            if (c.caches.len == 0) return embedBatchForward(w, c, x);
            const y = try w.o.forward(c.g, try beforeOutput(w, c, x));
            return if (w.tp_sharded and c.tp.active()) c.tp.allSum(c.g, y) else y;
        }

        /// The cached slot's rows before o_proj. KV append and causal attention stay whole across a row split.
        pub fn beforeOutput(w: *const Weights, c: *Ctx, x: Array) !Array {
            const g = c.g;
            const geo = &w.geo;
            const s = c.rows;
            const offset: c_int = @intCast(c.offset());
            const src = shared(w);
            const kev = opts.value_norm and w.k_eq_v;

            const fused_rows = w.qkv.built() and s <= FUSED_ROWS_MAX_M;
            const all: Array = if (fused_rows) try w.qkv.lin.forward(g, x) else .{};
            const q = if (fused_rows) try w.qkv.part(g, all, 0) else try w.q.forward(g, x);
            const q_r = try g.reshape(q, &.{ 1, s, geo.heads, geo.head_dim });
            var own_k: Array = .{};
            var own_v: Array = .{};
            if (src == null) {
                own_k = if (fused_rows) try w.qkv.part(g, all, 1) else try w.k.forward(g, x);
                own_v = if (kev) own_k else if (fused_rows) try w.qkv.part(g, all, 2) else try w.v.forward(g, x);
            }
            const window = windowOf(w);
            // A decode or verify step at hd 256: one kernel norms, transposes and ropes q and k (and norms v).
            var fused: ?[3]Array = null;
            const has_vn = opts.value_norm and w.v_norm.ctx != null;
            const kv_shape = [_]c_int{ 1, s, geo.kv_heads, geo.head_dim };
            if (src == null and !kev and qk_norm_rope.wideArmOk(256, geo, s) and (w.q_norm.ctx != null) == (w.k_norm.ctx != null) and
                (w.q_norm.ctx != null or !has_vn) and c.tree == null and qk_norm_rope.qkNormRopeFusedEnabled())
            blk: {
                const family: usize = if (window > 0) 0 else 1;
                const ang = qk_rope.angles(c, w.angles, family, geo.rope_dims, base(geo), geo.freqs, offset, s, 1.0, geo.rope_scale) catch break :blk;
                const v_r: Array = if (has_vn) try g.reshape(own_v, &kv_shape) else .{};
                const v_norm: Array = if (has_vn) w.v_norm else .{};
                fused = try qk_rope.fused256(g, q_r, try g.reshape(own_k, &kv_shape), v_r, w.q_norm, w.k_norm, v_norm, ang, c.shared.eps_arr, geo.heads, geo.kv_heads, s, geo.rope_dims);
            }
            // A decode or verify step at hd 128: the single-row sibling norms, transposes and ropes q and k;
            // the wide kernel takes S in 2..32. No v stage — v keeps the composed path, so a value-normed
            // layer declines the fused arm. A draft tree stays composed (row positions are not offset+p).
            if (fused == null and src == null and !kev and qk_norm_rope.wideArmOk(128, geo, s) and
                w.q_norm.ctx != null and w.k_norm.ctx != null and !has_vn and c.mrope == null and c.tree == null and qk_norm_rope.qkNormRopeFusedEnabled())
            blk: {
                const family: usize = if (window > 0) 0 else 1;
                const ang = qk_rope.angles(c, w.angles, family, geo.rope_dims, base(geo), geo.freqs, offset, s, 1.0, geo.rope_scale) catch break :blk;
                const pair: ?[2]Array = if (s == 1)
                    try qk_rope.fused128(g, q, own_k, w.q_norm, w.k_norm, ang, null, c.shared.eps_arr, geo.heads, geo.kv_heads, geo.rope_dims)
                else
                    try qk_rope.fused128Rows(g, q, own_k, w.q_norm, w.k_norm, ang, null, c.shared.eps_arr, geo.heads, geo.kv_heads, s, geo.rope_dims);
                if (pair) |p| fused = .{ p[0], p[1], .{} };
            }

            const q_rope = if (fused) |f| f[0] else blk: {
                const q_n = if (w.q_norm.ctx != null) try g.rmsNorm(q_r, w.q_norm, c.shared.eps) else q_r;
                break :blk try ropeAt(g, try g.transpose(q_n, &perm), geo, offset);
            };

            const total_kv = offset + s;
            const sv = sliding.view(window, geo.head_dim, total_kv, s);
            var view: abi.KvView = if (src) |l|
                try kv.view(c, c.cache(), l)
            else blk: {
                const kvs = if (fused) |f|
                    [2]Array{ f[1], if (f[2].ctx != null) f[2] else try g.transpose(try g.reshape(own_v, &kv_shape), &perm) }
                else
                    try ownKv(w, c, 1, own_k, own_v, Roper{ .geo = geo, .offset = offset });
                break :blk try kv.appendSliding(c, c.cache(), kvs[0], kvs[1], if (window > 0) sv.span else 0, window, w.ring);
            };
            defer kv.release(c, &view);
            const dv = kv.dense(view);
            // The keys the view holds: a ring's whole-buffer view starts past position 0.
            const kv_len: c_int = mlx.getShape(dv.k)[2];

            // The mode and mask the dense arms and the packed kernels share.
            var mode: [:0]const u8 = if (c.wide()) "causal" else "";
            var mask: Array = .{};
            if (banded(window, w.fit_causal, c.wide(), total_kv)) {
                const w_c: c_int = @intCast(window);
                if (c.wide()) {
                    mode = "array";
                    if (!sv.band_in_kernel) mask = try sliding.bandOnce(c, s, kv_len, w_c);
                } else {
                    const held: c_int = @intCast((try c.cacheOps()).len(c.cache(), src orelse c.layer));
                    if (held > w_c) {
                        mode = "array";
                        mask = try sliding.decodeOnce(c, @min(total_kv, w_c), w_c);
                    }
                }
            }

            // A caller's additive term (a left-padded prompt) reaches every layer's scores as an explicit array, the band
            // summed in on a sliding layer; the fused kernels mask from geometry alone and never see it.
            const extra = c.wide() and c.mask_add.ctx != null and !(window > 0 and c.mask_add_global_only);
            if (extra) {
                mode = "array";
                mask = if (window > 0) try g.add(try sliding.bandOnce(c, s, kv_len, @intCast(window)), c.mask_add) else c.mask_add;
            }

            var out: ?Array = null;
            if (extra) {} else if (view.packed_reads and kvq.kvAttnFusedEligible(&dv, s)) {
                if (std.mem.eql(u8, mode, "array") and mask.ctx == null) mask = try sliding.bandOnce(c, s, kv_len, @intCast(window));
                out = try own(g, try kvq.qkvAttnDecodeKernel(g.s, q_rope, &dv, geo.scale, mode, mask));
                if (out != null) kvq.logKvAttnFusedEngaged(&dv, q_rope, s);
            } else if (view.packed_reads and kvq.kvAttnVerifyEligible(&dv, s)) {
                out = try own(g, try kvq.qkvAttnVerifyKernel(g.s, q_rope, &dv, geo.scale, mode));
            }
            if (out == null) {
                if (std.mem.eql(u8, mode, "causal")) {
                    out = try own(g, try attn256.fusedSdpa256Prefill(g.s, q_rope, dv.k, dv.v, geo.scale, 0));
                    if (out == null) out = try own(g, try sdpa.splitCausalSdpa(g.s, q_rope, dv.k, dv.v, geo.scale));
                    if (out == null) out = try sdpaRaw(g, q_rope, dv.k, dv.v, geo.scale, "causal", .{}, sdpa.sdpaForceFused(q_rope, dv.k));
                } else if (std.mem.eql(u8, mode, "array")) {
                    if (c.wide() and !extra) out = try own(g, try attn256.fusedSdpa256Prefill(g.s, q_rope, dv.k, dv.v, geo.scale, @intCast(window)));
                    if (out == null) {
                        if (mask.ctx == null) mask = try sliding.bandOnce(c, s, kv_len, @intCast(window));
                        out = try sdpaRaw(g, q_rope, dv.k, dv.v, geo.scale, "array", mask, false);
                    }
                } else {
                    out = try sdpaRaw(g, q_rope, dv.k, dv.v, geo.scale, "", .{}, false);
                }
            }
            const flat = try g.mergeHeads(out.?);
            const g_pre: Array = if (opts.gate != .none and fused_rows and w.qkv.widths[3] != 0) try w.qkv.part(g, all, 3) else .{};
            return outGate(w, g, x, flat, g_pre);
        }

        /// A decoder embedder's padded batch `[N, S]` (no cache, every sequence from position 0): causal over its own
        /// rows, as the dense forward ran it through a fresh cache. Padding is on the right, behind every real row's
        /// causal reach, so the key mask is not read.
        fn embedBatchForward(w: *const Weights, c: *Ctx, x: Array) !Array {
            if (shared(w) != null or windowOf(w) > 0 or (opts.value_norm and w.k_eq_v)) return error.EmbedBatchUnsupported;
            const g = c.g;
            const geo = &w.geo;
            const n = c.slots;
            const s = c.rows;
            const fused_rows = w.qkv.built() and n * s <= FUSED_ROWS_MAX_M;
            const all: Array = if (fused_rows) try w.qkv.lin.forward(g, x) else .{};
            const q = if (fused_rows) try w.qkv.part(g, all, 0) else try w.q.forward(g, x);
            const own_k = if (fused_rows) try w.qkv.part(g, all, 1) else try w.k.forward(g, x);
            const own_v = if (fused_rows) try w.qkv.part(g, all, 2) else try w.v.forward(g, x);
            const q_r = try g.reshape(q, &.{ n, s, geo.heads, geo.head_dim });
            const q_n = if (w.q_norm.ctx != null) try g.rmsNorm(q_r, w.q_norm, c.shared.eps) else q_r;
            const q_rope = try ropeAt(g, try g.transpose(q_n, &perm), geo, 0);
            const kvs = try ownKv(w, c, n, own_k, own_v, Roper{ .geo = geo, .offset = 0 });
            var out: ?Array = if (s == 1) try sdpaRaw(g, q_rope, kvs[0], kvs[1], geo.scale, "", .{}, false) else null;
            if (out == null) out = try own(g, try attn256.fusedSdpa256Prefill(g.s, q_rope, kvs[0], kvs[1], geo.scale, 0));
            if (out == null) out = try own(g, try sdpa.splitCausalSdpa(g.s, q_rope, kvs[0], kvs[1], geo.scale));
            if (out == null) out = try sdpaRaw(g, q_rope, kvs[0], kvs[1], geo.scale, "causal", .{}, sdpa.sdpaForceFused(q_rope, kvs[0]));
            const g_pre: Array = if (opts.gate != .none and fused_rows and w.qkv.widths[3] != 0) try w.qkv.part(g, all, 3) else .{};
            const y = try w.o.forward(g, try outGate(w, g, x, try g.mergeHeads(out.?), g_pre));
            return if (w.tp_sharded and c.tp.active()) c.tp.allSum(g, y) else y;
        }

        /// N one-row slots: projections at width N, each slot roped at its own position, keys appended per slot
        /// (a sliding layer's cache keeping its window), then a per-slot or a padded stacked read.
        fn batchedForward(w: *const Weights, c: *Ctx, x: Array) !Array {
            const g = c.g;
            const geo = &w.geo;
            const n = c.slots;
            const s = c.rows;
            const offsets = (try qk_rope.dynOffsets(c, MAX_SLOTS)) orelse return error.TooManySlots;
            const src = shared(w);

            const q_r = try g.reshape(try w.q.forward(g, x), &.{ n, s, geo.heads, geo.head_dim });
            var own_k: Array = .{};
            var own_v: Array = .{};
            if (src == null) {
                own_k = try w.k.forward(g, x);
                own_v = if (opts.value_norm and w.k_eq_v) own_k else try w.v.forward(g, x);
            }

            // A multi-slot decode or verify at hd 128: one kernel norms, transposes and ropes q and
            // k over all `n*s` rows (slot i's row j sits at `offsets[i]+j`). The declines mirror the
            // single-slot arm — a value-normed layer keeps the composed chain and v's own norm.
            var fused: ?[2]Array = null;
            const has_vn = opts.value_norm and w.v_norm.ctx != null;
            const kev = opts.value_norm and w.k_eq_v;
            if (src == null and !kev and qk_norm_rope.wideArmOk(128, geo, n * s) and
                w.q_norm.ctx != null and w.k_norm.ctx != null and !has_vn and c.mrope == null and qk_norm_rope.qkNormRopeFusedEnabled())
            blk: {
                const ang = (try qk_rope.dynAngles(c, geo.rope_dims, base(geo), geo.freqs, offsets, geo.rope_scale)) orelse break :blk;
                fused = try qk_rope.fused128Rows(g, try g.reshape(q_r, &.{ 1, n * s, geo.heads * geo.head_dim }), try g.reshape(own_k, &.{ 1, n * s, geo.kv_heads * geo.head_dim }), w.q_norm, w.k_norm, ang, null, c.shared.eps_arr, geo.heads, geo.kv_heads, n * s, geo.rope_dims);
                if (fused != null and !batched_fused_logged) {
                    batched_fused_logged = true;
                    log.info("[attn] batched fused QK-norm+RoPE engaged: n={d} s={d} rd={d}\n", .{ n, s, geo.rope_dims });
                }
            }

            const q_rope = if (fused) |f| try dynRows(g, f[0], geo.heads, n, s, geo.head_dim) else blk: {
                const q_n = if (w.q_norm.ctx != null) try g.rmsNorm(q_r, w.q_norm, c.shared.eps) else q_r;
                break :blk try ropeDyn(g, try g.transpose(q_n, &perm), geo, offsets);
            };

            if (src == null) {
                const kvs: [2]Array = if (fused) |f|
                    .{ try dynRows(g, f[1], geo.kv_heads, n, s, geo.head_dim), try g.transpose(try g.reshape(own_v, &.{ n, s, geo.kv_heads, geo.head_dim }), &perm) }
                else
                    try ownKv(w, c, n, own_k, own_v, DynRoper{ .geo = geo, .offsets = offsets });
                try kv.appendRows(c, kvs[0], kvs[1], slot_reads.appendSpan(windowOf(w), geo.head_dim, s));
            }

            var views: [MAX_SLOTS]abi.KvView = undefined;
            var dense: [MAX_SLOTS]DenseKVView = undefined;
            var packed_reads: [MAX_SLOTS]bool = undefined;
            var got: usize = 0;
            defer for (views[0..got]) |*v| kv.release(c, v);
            for (c.caches, 0..) |h, i| {
                views[i] = try kv.view(c, h, src orelse c.layer);
                got = i + 1;
                dense[i] = kv.dense(views[i]);
                packed_reads[i] = views[i].packed_reads;
            }
            // A spoken frame must retain the solo reduction order even for
            // short prompts. Padding to a neighbour's length can change its codes.
            const attn = if (windowOf(w) > 0 and s > 1)
                try slot_reads.perSlotBanded(c, q_rope, dense[0..got], packed_reads[0..got], s, geo.scale, windowOf(w), w.fit_causal)
            else if (w.q.independent_rows or batched.batchedAttnPerSlot(dense[0..got]))
                try slot_reads.perSlot(g, q_rope, dense[0..got], packed_reads[0..got], s, geo.scale)
            else
                try slot_reads.stacked(g, q_rope, dense[0..got], s, geo.scale);
            const y = try w.o.forward(g, try outGate(w, g, x, try g.mergeHeads(attn), .{}));
            return if (w.tp_sharded and c.tp.active()) c.tp.allSum(g, y) else y;
        }

        /// The output gate over `flat` `[N, S, heads * head_dim]`: one exact dispatch where it serves, else
        /// sigmoid then a per-channel or per-head multiply. `g_pre` is the gate projection when the joined rows made it.
        fn outGate(w: *const Weights, parent: *Graph, x: Array, flat: Array, g_pre: Array) !Array {
            if (opts.gate == .none) return flat;
            var sc = parent.scope();
            defer sc.deinit();
            const g = &sc;
            const raw = if (g_pre.ctx != null) g_pre else try w.out_gate.forward(g, x);
            const heads: c_int = if (opts.gate == .head) w.geo.heads else 0;
            if (try gates.fusedSigmoidGateMul(g.s, flat, raw, heads)) |y| return parent.keep(try g.adopt(y));
            const sig = try g.sigmoid(raw);
            if (opts.gate == .channel) return parent.keep(try g.mul(flat, sig));
            const sh = ops.shape(flat);
            const a4 = try g.reshape(flat, &.{ sh[0], sh[1], heads, @divExact(sh[2], heads) });
            const g4 = try g.reshape(sig, &.{ sh[0], sh[1], heads, 1 });
            return parent.keep(try g.reshape(try g.mul(a4, g4), sh));
        }
    };
}

const Roper = struct {
    geo: *const Geo,
    offset: c_int,
    fn apply(r: Roper, g: *Graph, x: Array) !Array {
        return ropeAt(g, x, r.geo, r.offset);
    }
};

var batched_fused_logged = false;

const DynRoper = struct {
    geo: *const Geo,
    offsets: Array,
    fn apply(r: DynRoper, g: *Graph, x: Array) !Array {
        return ropeDyn(g, x, r.geo, r.offsets);
    }
};

fn base(geo: *const Geo) mlx.mlx_optional_float {
    return .{ .value = geo.rope_base, .has_value = geo.freqs.ctx == null };
}

/// The fused kernel emits `[1, H, N*S, D]` (heads-major rows); the batched slot reads want
/// `[N, H, S, D]` — the same elements re-laid, slots-major.
pub fn dynRows(g: *Graph, a: Array, h: c_int, n: c_int, s: c_int, d: c_int) !Array {
    return g.transpose(try g.reshape(a, &.{ h, n, s, d }), &.{ 1, 0, 2, 3 });
}

/// `x` `[B, H, S, D]` roped from `offset` (dynamic NTK's base for the positions it reaches).
pub fn ropeAt(g: *Graph, x: Array, geo: *const Geo, offset: c_int) !Array {
    if (geo.nope) return x;
    var b = base(geo);
    if (geo.ntk) |n| b.value = @floatCast(n.base(geo.rope_base, @intCast(geo.rope_dims), @intCast(offset + ops.shape(x)[2])));
    const r = try g.call(mlx.mlx_fast_rope, .{ x, geo.rope_dims, false, b, geo.rope_scale, offset, geo.freqs });
    return if (geo.mscale == 1.0) r else g.mulScalar(r, geo.mscale);
}

/// Each slot's rows roped from its own offset (a dynamic NTK model never batches).
pub fn ropeDyn(g: *Graph, x: Array, geo: *const Geo, offsets: Array) !Array {
    if (geo.nope) return x;
    const r = try g.call(mlx.mlx_fast_rope_dynamic, .{ x, geo.rope_dims, false, base(geo), geo.rope_scale, offsets, geo.freqs });
    return if (geo.mscale == 1.0) r else g.mulScalar(r, geo.mscale);
}

pub fn sdpaRaw(g: *Graph, q: Array, k: Array, v: Array, scale: f32, mode: [*:0]const u8, mask: Array, force: bool) !Array {
    return sdpaSinks(g, q, k, v, scale, mode, mask, .{}, force);
}

pub fn sdpaSinks(g: *Graph, q: Array, k: Array, v: Array, scale: f32, mode: [*:0]const u8, mask: Array, sinks: Array, force: bool) !Array {
    return g.call(mlx.mlx_fast_scaled_dot_product_attention, .{ q, k, v, scale, mode, mask, sinks, force });
}

pub fn own(g: *Graph, x: ?Array) !?Array {
    return if (x) |a| try g.adopt(a) else null;
}

// Bar: each scaling mlx-lm's `initialize_rope` builds ropes q as mlx-lm does (angle `p * scale / freqs[i]` over the
// scaled spectrum or dynamic NTK's base, NeoX halves, YaRN's factor after), against the host in f64, on both
// attention blocks.
test "decoder and gated attention: each rope scaling ropes as mlx-lm's initialize_rope does" {
    const scaled = @import("../../blocks/rope/scaled.zig");
    const gated = @import("gated_attention.zig");
    const a = std.testing.allocator;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const D = 64;
    const S = 5;
    const base_theta: f32 = 10000;
    const max_pos: u32 = 4096;
    const cases = [_]rope_scaling.Scaling{
        .none,
        .{ .linear = 4 },
        .{ .dynamic = 2 },
        .{ .yarn = .{ .factor = 4, .original_max_position_embeddings = 1024 } },
        .{ .llama3 = .{ .factor = 8, .original_max_position_embeddings = 2048 } },
    };
    var prng = std.Random.DefaultPrng.init(0x5ca1ed);
    var xs: [S * D]f32 = undefined;
    for (&xs) |*v| v.* = prng.random().floatNorm(f32);
    for (cases) |sc| for ([_]c_int{ 3, 5000 }) |off| {
        var g = ops.Graph.init(a, s);
        defer g.deinit();
        const x = try g.adopt(mlx.mlx_array_new_data(&xs, &[_]c_int{ 1, 1, S, D }, 4, .float32));
        const freqs: Array = if (try scaled.freqs(sc, D, base_theta)) |f| try g.adopt(f) else .{};
        const ms: f32 = @floatCast(rope_scaling.mscale(sc));
        const ntk = rope_scaling.ntk(sc, max_pos);
        const geo: Geo = .{ .heads = 1, .kv_heads = 1, .head_dim = D, .scale = 1, .rope_dims = D, .rope_base = base_theta, .rope_scale = rope_scaling.positionScale(sc), .freqs = freqs, .mscale = ms, .ntk = ntk };
        const table: Array = if (ms == 1.0) .{} else try g.adopt(try scaled.mscaleTable(ms, D, D, .float32, s));
        const ggeo: gated.Geo = .{ .heads = 1, .kv_heads = 1, .head_dim = D, .scale = 1, .rope_dims = D, .rope_base = base_theta, .yarn_freqs = freqs, .yarn_mscale = table, .yarn_factor = ms, .rope_scale = rope_scaling.positionScale(sc), .ntk = ntk };
        // The host reference.
        var inv: [D / 2]f64 = undefined;
        var f64s: [D / 2]f64 = undefined;
        if (rope_scaling.freqs(sc, &f64s, D, base_theta)) {
            for (&inv, f64s) |*o, f| o.* = 1.0 / @as(f64, @as(f32, @floatCast(f)));
        } else {
            const b: f64 = if (ntk) |n| n.base(base_theta, D, @intCast(off + S)) else base_theta;
            for (&inv, 0..) |*o, i| o.* = 1.0 / std.math.pow(f64, b, @as(f64, @floatFromInt(2 * i)) / D);
        }
        var want: [S * D]f64 = undefined;
        for (0..S) |t| for (0..D / 2) |i| {
            const p: f64 = @floatFromInt(@as(i64, off) + @as(i64, @intCast(t)));
            const ang = p * rope_scaling.positionScale(sc) * inv[i];
            const x1: f64 = xs[t * D + i];
            const x2: f64 = xs[t * D + i + D / 2];
            want[t * D + i] = (x1 * @cos(ang) - x2 * @sin(ang)) * ms;
            want[t * D + i + D / 2] = (x2 * @cos(ang) + x1 * @sin(ang)) * ms;
        };
        for ([_]Array{ try ropeAt(&g, x, &geo, off), try gated.ropeAt(&g, x, &ggeo, off) }) |got| {
            const c = try g.astype(got, .float32);
            try mlx.check(mlx.mlx_array_eval(c));
            const d = mlx.mlx_array_data_float32(c).?;
            for (want, d[0 .. S * D]) |w, v| try std.testing.expectApproxEqAbs(w, @as(f64, v), 2e-3);
        }
    };
}

// ── fused qk-norm+rope arms vs the composed chain ──

const KVCache = @import("../../kv/cache.zig").KVCache;
const cache_ops = @import("../../kv/cache_ops.zig");
const KVOps = cache_ops.For(cache_ops.Entry);
const host = @import("../../testing/kernel_contract/host.zig");
const gdnParityRand = @import("../../blocks/gdn/decode_fused.zig").gdnParityRand;
const gated_attention = @import("gated_attention.zig");
const laguna_attention = @import("laguna_attention.zig");
const MAX_BATCH_ROWS = @import("../run.zig").MAX_BATCH_ROWS;

const testing = std.testing;

const DriveOut = struct { out: []f64, fires: u64 };

/// One `B` attention forward over a fresh cache and shared block. `fused` pins
/// the arm via `qk_fused_override` (false = the shipped composed chain); `tree`
/// hands the ctx a chain-shaped draft tree. `fires` counts the arm's launches
/// in the forward, so an engaged case proves the arm ran rather than declined.
fn driveAttention(comptime B: type, w: *const B.Weights, x: Array, rows: c_int, fused: ?bool, tree: bool, a: std.mem.Allocator, s: mlx.mlx_stream) !DriveOut {
    return driveAttentionAt(B, w, x, rows, 64, fused, tree, a, s);
}

/// The driveAttention driver with a caller-chosen first position — the arm's
/// live-KV bound is `position + rows`, so a large `position` exercises the
/// >4096 ceiling without a real 4K context.
fn driveAttentionAt(comptime B: type, w: *const B.Weights, x: Array, rows: c_int, position: u32, fused: ?bool, tree: bool, a: std.mem.Allocator, s: mlx.mlx_stream) !DriveOut {
    qk_norm_rope.qk_fused_override = fused;
    defer qk_norm_rope.qk_fused_override = null;
    const before = qk_norm_rope.qk_fused_fires;
    var g = ops.Graph.init(a, s);
    defer g.deinit();
    var kvc = try KVCache.init(a, 1);
    defer kvc.deinit();
    var slot: KVOps.Slot = .{ .kv = &kvc };
    const handles = [_]abi.Handle{slot.handle()};
    var shared = block.Shared.init(1.0e-6, 1.0e-6);
    defer shared.deinit();
    var tr: ?block.Tree = null;
    var depth: [32]i32 = undefined;
    var path: [32 * 32]i32 = @splat(0);
    const w_n: usize = @intCast(rows);
    if (tree) {
        // A chain: row r sits at depth r over the window rows 0..r.
        for (0..w_n) |r| {
            depth[r] = @intCast(r);
            for (0..r + 1) |d| path[r * w_n + d] = @intCast(d);
        }
        tr = .{
            .table = try g.fromSlice(i32, &.{0}, &.{1}),
            .attn = .{
                .depth = try g.fromSlice(i32, depth[0..w_n], &.{rows}),
                .path = try g.fromSlice(i32, path[0 .. w_n * w_n], &.{ rows, rows }),
                .max_depth = rows - 1,
            },
        };
    }
    var c = Ctx{
        .g = &g,
        .mode = if (rows > 1) .verify else .decode,
        .rows = rows,
        .positions = &.{position},
        .caches = &handles,
        .cache_ops = &KVOps.ops,
        .shared = &shared,
        .tree = tr,
    };
    const out = try B.forward(w, &c, x);
    return .{ .out = try host.read(a, out, s), .fires = qk_norm_rope.qk_fused_fires - before };
}

/// The batched-rows sibling: `slots` fresh caches at `positions` (one first-position per slot)
/// through `.batched_rows`; the forward's memo rides along so the shared dyn offsets/table get
/// the same recall/remember coverage a real forward gives them.
fn driveBatched(comptime B: type, w: *const B.Weights, x: Array, slots: c_int, rows: c_int, positions: []const u32, fused: ?bool, a: std.mem.Allocator, s: mlx.mlx_stream) !DriveOut {
    return driveBatchedAfter(B, w, x, slots, rows, positions, null, fused, a, s);
}

/// The driveBatched driver whose slots already hold their first `positions[i]` rows of `past` (as keys and as values).
/// One slot runs the ordinary `.decode` read.
fn driveBatchedAfter(comptime B: type, w: *const B.Weights, x: Array, slots: c_int, rows: c_int, positions: []const u32, past: ?Array, fused: ?bool, a: std.mem.Allocator, s: mlx.mlx_stream) !DriveOut {
    qk_norm_rope.qk_fused_override = fused;
    defer qk_norm_rope.qk_fused_override = null;
    const before = qk_norm_rope.qk_fused_fires;
    var g = ops.Graph.init(a, s);
    defer g.deinit();
    const n: usize = @intCast(slots);
    var kvcs: [MAX_BATCH_ROWS]KVCache = undefined;
    var slot_arr: [MAX_BATCH_ROWS]KVOps.Slot = undefined;
    var handles: [MAX_BATCH_ROWS]abi.Handle = undefined;
    for (0..n) |i| {
        kvcs[i] = try KVCache.init(a, 1);
        slot_arr[i] = .{ .kv = &kvcs[i] };
        handles[i] = slot_arr[i].handle();
    }
    defer {
        for (0..n) |i| kvcs[i].deinit();
    }
    if (past) |rows_before| for (handles[0..n], positions) |h, len| {
        const sh = mlx.getShape(rows_before);
        const kv_rows: abi.Array = .{ .ctx = (try g.slice(rows_before, &.{ 0, 0, 0, 0 }, &.{ 1, sh[1], @intCast(len), sh[3] })).ctx };
        var seen: abi.KvView = .{};
        if (!KVOps.ops.append(h, 0, kv_rows, kv_rows, 0, .{ .ctx = s.ctx }, &seen).isOk()) return error.CacheOpFailed;
        KVOps.ops.release(&seen);
    };
    var shared = block.Shared.init(1.0e-6, 1.0e-6);
    defer shared.deinit();
    var memo = block.Memo{ .g = &g };
    var c = Ctx{
        .g = &g,
        .mode = if (past != null and slots == 1) .decode else .batched_rows,
        .rows = rows,
        .slots = slots,
        .positions = positions,
        .caches = handles[0..n],
        .cache_ops = &KVOps.ops,
        .shared = &shared,
        .memo = &memo,
    };
    const out = try B.forward(w, &c, x);
    return .{ .out = try host.read(a, out, s), .fires = qk_norm_rope.qk_fused_fires - before };
}

test "attention blocks: every slot of the engine's widest batch reads as it does alone" {
    const a = testing.allocator;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var prng = std.Random.DefaultPrng.init(0x5107);
    const rnd = prng.random();
    const n = MAX_BATCH_ROWS;
    const w = try gdnParityRand(rnd, &.{ 32, 32 }, 0.5, .float32, s);
    defer _ = mlx.mlx_array_free(w);
    const norm = try gdnParityRand(rnd, &.{16}, 1.0, .float32, s);
    defer _ = mlx.mlx_array_free(norm);
    const x = try gdnParityRand(rnd, &.{ n, 1, 32 }, 1.0, .float32, s);
    defer _ = mlx.mlx_array_free(x);
    const past = try gdnParityRand(rnd, &.{ 1, 2, 1030, 16 }, 1.0, .float32, s);
    defer _ = mlx.mlx_array_free(past);
    const geo = Geo{ .heads = 2, .kv_heads = 2, .head_dim = 16, .scale = 0.25, .rope_dims = 16, .rope_base = 10000.0, .rope_scale = 1.0 };
    const D = DecoderAttention(.{});
    const G = gated_attention.GatedAttention;
    const L = laguna_attention.LagunaAttention(.{});
    const dw = D.Weights{ .q = .{ .w = w }, .k = .{ .w = w }, .v = .{ .w = w }, .o = .{ .w = w }, .q_norm = norm, .k_norm = norm, .geo = geo };
    const gw = G.Weights{ .q = .{ .lin = .{ .w = w } }, .k = .{ .lin = .{ .w = w } }, .v = .{ .lin = .{ .w = w } }, .o = .{ .lin = .{ .w = w } }, .q_norm = norm, .k_norm = norm, .geo = .{ .heads = 2, .kv_heads = 2, .head_dim = 16, .scale = 0.25, .rope_dims = 16, .rope_base = 10000.0, .output_gate = false } };
    const lw = L.Weights{ .q = .{ .w = w }, .k = .{ .w = w }, .v = .{ .w = w }, .o = .{ .w = w }, .q_norm = norm, .k_norm = norm, .geo = geo };
    // Short histories take the stacked, masked read; one of 1,024 rows or more sends the whole batch slot by slot.
    for ([_]u32{ 5, 1030 }) |last| {
        var at: [n]u32 = undefined;
        for (&at, 0..) |*p, i| p.* = @intCast(1 + i % 7);
        at[n - 1] = last;
        inline for (.{ D, G, L }, .{ &dw, &gw, &lw }) |B, weights| {
            const all = try driveBatchedAfter(B, weights, x, n, 1, &at, past, false, a, s);
            defer a.free(all.out);
            const width = all.out.len / n;
            for (0..n) |i| {
                var g = ops.Graph.init(a, s);
                defer g.deinit();
                const lo: c_int = @intCast(i);
                const alone = try driveBatchedAfter(B, weights, try g.slice(x, &.{ lo, 0, 0 }, &.{ lo + 1, 1, 32 }), 1, 1, at[i..][0..1], past, false, a, s);
                defer a.free(alone.out);
                for (alone.out, all.out[i * width ..][0..width]) |want, got| try testing.expectApproxEqAbs(want, got, 1e-4);
            }
        }
    }
}

test "attention blocks: the fused qk-norm+rope arms are bit-equal to the composed chain" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    // Without Metal every arm is the composed chain.
    const fused: u64 = @intFromBool(mlx.metalKernelsAvailable());
    const a = testing.allocator;
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0xD0C4);
    const rnd = prng.random();
    const H: c_int = 64;
    const hd: c_int = 128;
    const hq: c_int = 2;
    const hk: c_int = 1;
    const wq = try gdnParityRand(rnd, &.{ H, hq * hd }, 0.5, .bfloat16, s);
    defer _ = mlx.mlx_array_free(wq);
    const wk = try gdnParityRand(rnd, &.{ H, hk * hd }, 0.5, .bfloat16, s);
    defer _ = mlx.mlx_array_free(wk);
    const wv = try gdnParityRand(rnd, &.{ H, hk * hd }, 0.5, .bfloat16, s);
    defer _ = mlx.mlx_array_free(wv);
    const wo = try gdnParityRand(rnd, &.{ hq * hd, H }, 0.5, .bfloat16, s);
    defer _ = mlx.mlx_array_free(wo);
    const nq = try gdnParityRand(rnd, &.{hd}, 1.0, .bfloat16, s);
    defer _ = mlx.mlx_array_free(nq);
    const nk = try gdnParityRand(rnd, &.{hd}, 1.0, .bfloat16, s);
    defer _ = mlx.mlx_array_free(nk);
    const nv = try gdnParityRand(rnd, &.{hd}, 1.0, .bfloat16, s);
    defer _ = mlx.mlx_array_free(nv);
    const x1 = try gdnParityRand(rnd, &.{ 1, 1, H }, 1.0, .bfloat16, s);
    defer _ = mlx.mlx_array_free(x1);
    const x4 = try gdnParityRand(rnd, &.{ 1, 4, H }, 1.0, .bfloat16, s);
    defer _ = mlx.mlx_array_free(x4);
    const geo = Geo{ .heads = hq, .kv_heads = hk, .head_dim = hd, .scale = 0.08838834764831845, .rope_dims = 128, .rope_base = 500000.0, .rope_scale = 1.0 };

    const D = DecoderAttention(.{});
    var dw = D.Weights{ .q = .{ .w = wq }, .k = .{ .w = wk }, .v = .{ .w = wv }, .o = .{ .w = wo }, .q_norm = nq, .k_norm = nk, .geo = geo };
    for ([_]c_int{ 1, 4 }) |rows| {
        const x = if (rows == 1) x1 else x4;
        const ref = try driveAttention(D, &dw, x, rows, false, false, a, s);
        defer a.free(ref.out);
        try testing.expectEqual(@as(u64, 0), ref.fires);
        const got = try driveAttention(D, &dw, x, rows, true, false, a, s);
        defer a.free(got.out);
        try testing.expectEqual(fused, got.fires);
        try testing.expectEqualSlices(f64, ref.out, got.out);
    }
    // A draft tree keeps the composed chain (tree rows do not sit at offset+p);
    // nothing downstream reads it here, so the output keeps the chain's bits.
    {
        const ref = try driveAttention(D, &dw, x4, 4, false, false, a, s);
        defer a.free(ref.out);
        const got = try driveAttention(D, &dw, x4, 4, true, true, a, s);
        defer a.free(got.out);
        try testing.expectEqual(@as(u64, 0), got.fires);
        try testing.expectEqualSlices(f64, ref.out, got.out);
    }
    // The hd-256 arm now serves verify widths too — same engaged + bit-equal
    // contract at S=1 and S=4 (q/k norms bound, no v stage needed here).
    {
        const wq256 = try gdnParityRand(rnd, &.{ H, 256 }, 0.5, .bfloat16, s);
        defer _ = mlx.mlx_array_free(wq256);
        const wk256 = try gdnParityRand(rnd, &.{ H, 256 }, 0.5, .bfloat16, s);
        defer _ = mlx.mlx_array_free(wk256);
        const wv256 = try gdnParityRand(rnd, &.{ H, 256 }, 0.5, .bfloat16, s);
        defer _ = mlx.mlx_array_free(wv256);
        const wo256 = try gdnParityRand(rnd, &.{ 256, H }, 0.5, .bfloat16, s);
        defer _ = mlx.mlx_array_free(wo256);
        const nq256 = try gdnParityRand(rnd, &.{256}, 1.0, .bfloat16, s);
        defer _ = mlx.mlx_array_free(nq256);
        const nk256 = try gdnParityRand(rnd, &.{256}, 1.0, .bfloat16, s);
        defer _ = mlx.mlx_array_free(nk256);
        const geo256 = Geo{ .heads = 1, .kv_heads = 1, .head_dim = 256, .scale = 0.0625, .rope_dims = 128, .rope_base = 500000.0, .rope_scale = 1.0 };
        var dw256 = D.Weights{ .q = .{ .w = wq256 }, .k = .{ .w = wk256 }, .v = .{ .w = wv256 }, .o = .{ .w = wo256 }, .q_norm = nq256, .k_norm = nk256, .geo = geo256 };
        for ([_]c_int{ 1, 4 }) |rows| {
            const x = if (rows == 1) x1 else x4;
            const ref = try driveAttention(D, &dw256, x, rows, false, false, a, s);
            defer a.free(ref.out);
            try testing.expectEqual(@as(u64, 0), ref.fires);
            const got = try driveAttention(D, &dw256, x, rows, true, false, a, s);
            defer a.free(got.out);
            try testing.expectEqual(fused, got.fires);
            try testing.expectEqualSlices(f64, ref.out, got.out);
        }
    }

    // A bound value norm declines the arm (it has no v stage).
    {
        const DV = DecoderAttention(.{ .value_norm = true });
        var dvw = DV.Weights{ .q = .{ .w = wq }, .k = .{ .w = wk }, .v = .{ .w = wv }, .o = .{ .w = wo }, .q_norm = nq, .k_norm = nk, .v_norm = nv, .geo = geo };
        const ref = try driveAttention(DV, &dvw, x1, 1, false, false, a, s);
        defer a.free(ref.out);
        const got = try driveAttention(DV, &dvw, x1, 1, true, false, a, s);
        defer a.free(got.out);
        try testing.expectEqual(@as(u64, 0), got.fires);
        try testing.expectEqualSlices(f64, ref.out, got.out);
    }

    // The batched-rows arm: n slots at unequal offsets through the wide kernel
    // (the memoized dyn table), bit-equal to the composed chain at n=2 and n=4.
    {
        const x2 = try gdnParityRand(rnd, &.{ 2, 1, H }, 1.0, .bfloat16, s);
        defer _ = mlx.mlx_array_free(x2);
        const xb4 = try gdnParityRand(rnd, &.{ 4, 1, H }, 1.0, .bfloat16, s);
        defer _ = mlx.mlx_array_free(xb4);
        const ref2 = try driveBatched(D, &dw, x2, 2, 1, &.{ 64, 200 }, false, a, s);
        defer a.free(ref2.out);
        const got2 = try driveBatched(D, &dw, x2, 2, 1, &.{ 64, 200 }, true, a, s);
        defer a.free(got2.out);
        try testing.expectEqual(fused, got2.fires);
        try testing.expectEqualSlices(f64, ref2.out, got2.out);
        const ref4 = try driveBatched(D, &dw, xb4, 4, 1, &.{ 5, 64, 1024, 4091 }, false, a, s);
        defer a.free(ref4.out);
        const got4 = try driveBatched(D, &dw, xb4, 4, 1, &.{ 5, 64, 1024, 4091 }, true, a, s);
        defer a.free(got4.out);
        try testing.expectEqual(fused, got4.fires);
        try testing.expectEqualSlices(f64, ref4.out, got4.out);
        // A value-normed batch keeps the composed chain (the arm has no v stage).
        const DV2 = DecoderAttention(.{ .value_norm = true });
        var dvw2 = DV2.Weights{ .q = .{ .w = wq }, .k = .{ .w = wk }, .v = .{ .w = wv }, .o = .{ .w = wo }, .q_norm = nq, .k_norm = nk, .v_norm = nv, .geo = geo };
        const refd = try driveBatched(DV2, &dvw2, x2, 2, 1, &.{ 64, 200 }, false, a, s);
        defer a.free(refd.out);
        const gotd = try driveBatched(DV2, &dvw2, x2, 2, 1, &.{ 64, 200 }, true, a, s);
        defer a.free(gotd.out);
        try testing.expectEqual(@as(u64, 0), gotd.fires);
        try testing.expectEqualSlices(f64, refd.out, gotd.out);
    }

    // GatedAttention's arm at both widths; the chain-shaped tree takes the
    // arm's depth gather (its only tree path — the composed chain errors out).
    const GA = gated_attention.GatedAttention;
    var gw = GA.Weights{
        .q = .{ .lin = .{ .w = wq } },
        .k = .{ .lin = .{ .w = wk } },
        .v = .{ .lin = .{ .w = wv } },
        .o = .{ .lin = .{ .w = wo } },
        .q_norm = nq,
        .k_norm = nk,
        .geo = .{ .heads = hq, .kv_heads = hk, .head_dim = hd, .scale = geo.scale, .rope_dims = 128, .rope_base = geo.rope_base, .output_gate = false },
    };
    for ([_]c_int{ 1, 4 }) |rows| {
        const x = if (rows == 1) x1 else x4;
        const ref = try driveAttention(GA, &gw, x, rows, false, false, a, s);
        defer a.free(ref.out);
        try testing.expectEqual(@as(u64, 0), ref.fires);
        const got = try driveAttention(GA, &gw, x, rows, true, false, a, s);
        defer a.free(got.out);
        try testing.expectEqual(fused, got.fires);
        try testing.expectEqualSlices(f64, ref.out, got.out);
    }
    if (fused == 1) {
        const ref = try driveAttention(GA, &gw, x4, 4, false, false, a, s);
        defer a.free(ref.out);
        const got = try driveAttention(GA, &gw, x4, 4, true, true, a, s);
        defer a.free(got.out);
        try testing.expectEqual(fused, got.fires);
        try testing.expectEqual(ref.out.len, got.out.len);
        // The tree sdpa kernel orders reductions differently from the chain's;
        // a chain tree gives the same positions and ancestors, so the rows
        // agree within bf16 rounding rather than bit for bit.
        var maxd: f64 = 0;
        for (ref.out, got.out) |r, v| maxd = @max(maxd, @abs(r - v));
        try testing.expect(maxd < 0.05);
    }

    // LagunaAttention's arms: S=1 decode and S=4 verify through the fused path,
    // bit-equal to the composed chain.
    const LA = laguna_attention.LagunaAttention(.{});
    var lw = LA.Weights{ .q = .{ .w = wq }, .k = .{ .w = wk }, .v = .{ .w = wv }, .o = .{ .w = wo }, .q_norm = nq, .k_norm = nk, .geo = geo };
    for ([_]c_int{ 1, 4 }) |rows| {
        const x = if (rows == 1) x1 else x4;
        const ref = try driveAttention(LA, &lw, x, rows, false, false, a, s);
        defer a.free(ref.out);
        try testing.expectEqual(@as(u64, 0), ref.fires);
        const got = try driveAttention(LA, &lw, x, rows, true, false, a, s);
        defer a.free(got.out);
        try testing.expectEqual(fused, got.fires);
        try testing.expectEqualSlices(f64, ref.out, got.out);
    }
    // n=2 batched rows at unequal offsets ride the shared dyn table — same
    // engaged + bit-equal contract.
    {
        const x2 = try gdnParityRand(rnd, &.{ 2, 1, H }, 1.0, .bfloat16, s);
        defer _ = mlx.mlx_array_free(x2);
        const ref = try driveBatched(LA, &lw, x2, 2, 1, &.{ 64, 200 }, false, a, s);
        defer a.free(ref.out);
        const got = try driveBatched(LA, &lw, x2, 2, 1, &.{ 64, 200 }, true, a, s);
        defer a.free(got.out);
        try testing.expectEqual(fused, got.fires);
        try testing.expectEqualSlices(f64, ref.out, got.out);
    }
    // A NoPE layer declines the wide arm past the solo row (fires == 0 at S=4)
    // and stays on the narrow arm at S=1 — both bit-equal to the chain.
    {
        var geon = geo;
        geon.nope = true;
        var lnw = LA.Weights{ .q = .{ .w = wq }, .k = .{ .w = wk }, .v = .{ .w = wv }, .o = .{ .w = wo }, .q_norm = nq, .k_norm = nk, .geo = geon };
        const ref = try driveAttention(LA, &lnw, x4, 4, false, false, a, s);
        defer a.free(ref.out);
        const got = try driveAttention(LA, &lnw, x4, 4, true, false, a, s);
        defer a.free(got.out);
        try testing.expectEqual(@as(u64, 0), got.fires);
        try testing.expectEqualSlices(f64, ref.out, got.out);
        const ref1 = try driveAttention(LA, &lnw, x1, 1, false, false, a, s);
        defer a.free(ref1.out);
        const got1 = try driveAttention(LA, &lnw, x1, 1, true, false, a, s);
        defer a.free(got1.out);
        try testing.expectEqual(fused, got1.fires);
        try testing.expectEqualSlices(f64, ref1.out, got1.out);
    }
    // Past the wide dispatch's 4096-KV ceiling: the solo row keeps the narrow
    // fused arm (main fused it at any length) while verify-width rows decline
    // to the composed chain — both still bit-equal.
    {
        const ref = try driveAttentionAt(LA, &lw, x1, 1, 5000, false, false, a, s);
        defer a.free(ref.out);
        const got = try driveAttentionAt(LA, &lw, x1, 1, 5000, true, false, a, s);
        defer a.free(got.out);
        try testing.expectEqual(fused, got.fires);
        try testing.expectEqualSlices(f64, ref.out, got.out);
        const ref4 = try driveAttentionAt(LA, &lw, x4, 4, 5000, false, false, a, s);
        defer a.free(ref4.out);
        const got4 = try driveAttentionAt(LA, &lw, x4, 4, 5000, true, false, a, s);
        defer a.free(got4.out);
        try testing.expectEqual(@as(u64, 0), got4.fires);
        try testing.expectEqualSlices(f64, ref4.out, got4.out);
    }
}
