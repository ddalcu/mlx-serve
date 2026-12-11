//! MiniMax Sparse Attention 2 (MSA2, arXiv:2612.07395):
//! 1. `Msa2Config`: MiniMax-M4 geometry (128 Q heads, 1 shared KV head, d_h=256, d_R=64, d_v=192,
//!    16-token blocks = 4096 B FP8 page aligned with MFlashKV 4 KiB SSD I/O).
//! 2. `softmaxPoolCompress` & `Msa2IndexCache` (Eq. 4): learned 4x softmax-pool index key compression
//!    with an incremental tail buffer for autoregressive decoding.
//! 3. `indexScoreAndTopK` (Eq. 5 & 8): exp-free Max-Max multi-head block scoring with causal
//!    visibility, sink + local pinning, and deterministic tie-breaking.
//! 4. `sharedKvSparseAttention` (Eq. 2 & 3): shared-KV MQA sparse attention using the rotary-free
//!    value tail `kv[:, :, :, rope_dim:]` (no VO-RoPE inverse rotation), with separate gather-decode
//!    (`S_q == 1`) and chunked gather-prefill (`S_q > 1`) paths and zero full-L dense masks.
//! 5. `Msa2LookaheadSchedule` (Eq. 3 / Fig. 1): 2-layer lookahead ring routing detached pre-MoE
//!    residuals `x'_{n-2}` to run layer `n`'s indexer after layer `n-2`'s attention so `MFlashStore`
//!    can prefetch misses asynchronously during layer `n-1`.

const std = @import("std");
const ops = @import("../../../mlx/ops.zig");
const env = @import("../../../env.zig");
const sparse_select = @import("sparse_block/select.zig");
const sparse_decode = @import("sparse_block/decode.zig");
const mflash_pager = @import("../../kv/mflash_pager.zig");
/// MFlashKV 4 KiB SSD page size in bytes.
pub const MFLASH_PAGE_BYTES: u32 = 4096;

/// Sentinel stored in trailing slots of `selected_blocks` for early prefill rows whose
/// causally visible block count is smaller than `k_eff`.
pub const INVALID_BLOCK_ID: i32 = -1;

/// Baseline 4-head separate K/V elements per token (4 KV heads * {K, V} * d=128 = 1024)
/// used to express MSA2's KV compression ratio vs MSA.
pub const MSA_BASELINE_KV_ELEMS_PER_TOKEN: u32 = 4 * 2 * 128;

/// Chunk size along `S_q` for prefill gather-attention to bound peak gathered KV memory.
const PREFILL_ROW_CHUNK: c_int = 32;

/// MiniMax Sparse Attention 2 configuration (defaults match MiniMax-M4).
pub const Msa2Config = struct {
    num_heads: u32 = 128,
    num_kv_heads: u32 = 1,
    head_dim: u32 = 256,
    rope_dim: u32 = 64,
    index_heads: u32 = 16,
    index_head_dim: u32 = 128,
    block_size: u32 = 16,
    pool_stride: u32 = 4,
    top_k_blocks: u32 = 128,
    sink_blocks: u32 = 1,
    lookahead_layers: u32 = 2,

    /// Rotary-free value dimension `d_v = head_dim - rope_dim` (192 for default config).
    pub fn valueDim(cfg: Msa2Config) u32 {
        return cfg.head_dim - cfg.rope_dim;
    }

    /// Alias for `valueDim`.
    pub fn value_dim(cfg: Msa2Config) u32 {
        return cfg.valueDim();
    }

    /// Number of pooled index keys owned by each KV block (`block_size / pool_stride`).
    pub fn pooledKeysPerBlock(cfg: Msa2Config) u32 {
        return @divExact(cfg.block_size, cfg.pool_stride);
    }

    /// Query heads per KV head (`num_heads / num_kv_heads`).
    pub fn gqaRatio(cfg: Msa2Config) u32 {
        return @divExact(cfg.num_heads, cfg.num_kv_heads);
    }

    /// Bytes occupied by one FP8 KV block (`num_kv_heads * block_size * head_dim`).
    /// For default MQA config (`1 * 16 * 256`), equals exactly 4096 bytes = 1 MFlashKV SSD page.
    pub fn fp8BlockBytes(cfg: Msa2Config) u32 {
        return cfg.num_kv_heads * cfg.block_size * cfg.head_dim;
    }

    /// KV cache reduction factor vs 4-head separate K/V MSA baseline (`4.0` for default config).
    pub fn kvCompressionRatioVsMsa(cfg: Msa2Config) f32 {
        const denom: f32 = @floatFromInt(cfg.num_kv_heads * cfg.head_dim);
        return @as(f32, @floatFromInt(MSA_BASELINE_KV_ELEMS_PER_TOKEN)) / denom;
    }

    pub fn validate(cfg: Msa2Config) error{InvalidMsa2Config}!void {
        if (cfg.num_heads == 0 or cfg.num_kv_heads == 0) return error.InvalidMsa2Config;
        if (cfg.num_heads % cfg.num_kv_heads != 0) return error.InvalidMsa2Config;
        if (cfg.head_dim == 0 or cfg.rope_dim >= cfg.head_dim) return error.InvalidMsa2Config;
        if (cfg.index_heads == 0 or cfg.index_head_dim == 0) return error.InvalidMsa2Config;
        if (cfg.block_size == 0 or cfg.pool_stride == 0) return error.InvalidMsa2Config;
        if (cfg.block_size % cfg.pool_stride != 0) return error.InvalidMsa2Config;
        if (cfg.top_k_blocks == 0) return error.InvalidMsa2Config;
        if (@as(u64, cfg.sink_blocks) + 1 > cfg.top_k_blocks) return error.InvalidMsa2Config;
    }
};

/// Free helper returning FP8 KV block size in bytes (`block_size * head_dim` for MQA).
pub fn fp8BlockBytes(cfg: Msa2Config) u32 {
    return cfg.fp8BlockBytes();
}

comptime {
    const def = Msa2Config{};
    std.debug.assert(def.fp8BlockBytes() == MFLASH_PAGE_BYTES);
    std.debug.assert(def.valueDim() == 192);
    std.debug.assert(def.pooledKeysPerBlock() == 4);
}

// ── Eq. 4: Learned 4x Softmax Pool Index Compression & Incremental Cache ──

/// Compress raw index keys `k_idx` `[B, L, d_I]` by factor `C = pool_stride` using learnable
/// probe `q_hat` `[d_I]` (MSA2 Eq. 4):
///   w_j = softmax_{j in W_g}(<q_hat, k_j> / sqrt(d_I))
///   k_bar_g = sum_{j in W_g} w_j * k_j
/// Output shape: `[B, L / C, d_I]` in `k_idx`'s dtype.
pub fn softmaxPoolCompress(
    g: *ops.Graph,
    k_idx: ops.Array,
    q_hat: ops.Array,
    pool_stride: u32,
) !ops.Array {
    var c = g.scope();
    defer c.deinit();

    if (pool_stride == 0) return error.InvalidPoolStride;
    const ksh = ops.shape(k_idx);
    if (ksh.len != 3) return error.InvalidIndexKeyShape;
    const b = ksh[0];
    const seq_len = ksh[1];
    const d_i = ksh[2];
    if (b <= 0 or seq_len < 0 or d_i <= 0) return error.InvalidIndexKeyShape;

    const qsh = ops.shape(q_hat);
    var q_elems: c_int = 1;
    for (qsh) |dim| q_elems *= dim;
    if (q_elems != d_i) return error.InvalidProbeShape;

    const stride_i: c_int = @intCast(pool_stride);
    if (@rem(seq_len, stride_i) != 0) return error.LengthNotDivisibleByPoolStride;

    const orig_dt = ops.dtype(k_idx);
    if (seq_len == 0) {
        return g.keep(try c.zeros(&.{ b, 0, d_i }, orig_dt));
    }

    const num_groups = @divExact(seq_len, stride_i);
    const k_f32 = if (orig_dt == .float32) k_idx else try c.astype(k_idx, .float32);
    const q_f32 = if (ops.dtype(q_hat) == .float32) q_hat else try c.astype(q_hat, .float32);

    const k_win = try c.reshape(k_f32, &.{ b, num_groups, stride_i, d_i });
    const q_col = try c.reshape(q_f32, &.{ d_i, 1 });
    const inv_sqrt_d: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d_i)));

    // [B, G, C, d_I] @ [d_I, 1] -> [B, G, C, 1]
    const logits = try c.mulScalar(try c.matmul(k_win, q_col), inv_sqrt_d);
    const weights = try c.softmax(logits, 2, true);
    const pooled_f32 = try c.sum(try c.mul(weights, k_win), 2, false);
    const out = if (orig_dt == .float32) pooled_f32 else try c.astype(pooled_f32, orig_dt);
    return g.keep(out);
}

/// Incremental compressed index key cache for autoregressive decoding.
/// Stores `[B, num_pooled, d_I]` compressed keys plus an uncompressed tail buffer of up to
/// `pool_stride - 1` tokens; every time the tail reaches `pool_stride`, automatically runs
/// `softmaxPoolCompress` and appends the resulting pooled key(s).
pub const Msa2IndexCache = struct {
    cfg: Msa2Config,
    store: ops.Graph,
    pooled_k: ?ops.Array = null,
    tail_k: ?ops.Array = null,
    batch_size: c_int = 0,
    num_pooled: usize = 0,
    tail_len: usize = 0,
    total_tokens: usize = 0,

    pub fn init(allocator: std.mem.Allocator, stream: ops.Stream, cfg: Msa2Config) !Msa2IndexCache {
        try cfg.validate();
        return .{
            .cfg = cfg,
            .store = ops.Graph.init(allocator, stream),
        };
    }

    pub fn deinit(self: *Msa2IndexCache) void {
        self.pooled_k = null;
        self.tail_k = null;
        self.store.deinit();
    }

    pub fn reset(self: *Msa2IndexCache) void {
        if (self.pooled_k) |pk| self.store.drop(pk);
        if (self.tail_k) |tk| self.store.drop(tk);
        self.pooled_k = null;
        self.tail_k = null;
        self.batch_size = 0;
        self.num_pooled = 0;
        self.tail_len = 0;
        self.total_tokens = 0;
    }

    /// Append `k_new` `[B, S, d_I]` using probe `q_hat` `[d_I]`.
    pub fn append(self: *Msa2IndexCache, k_new: ops.Array, q_hat: ops.Array) !void {
        const ksh = ops.shape(k_new);
        if (ksh.len != 3) return error.InvalidIndexKeyShape;
        const b = ksh[0];
        const s = ksh[1];
        const d_i = ksh[2];
        if (b <= 0 or s < 0 or d_i != @as(c_int, @intCast(self.cfg.index_head_dim))) {
            return error.InvalidIndexKeyShape;
        }
        if (self.batch_size == 0) {
            self.batch_size = b;
        } else if (self.batch_size != b) {
            return error.BatchSizeMismatch;
        }
        if (s == 0) return;

        var c = self.store.scope();
        defer c.deinit();

        const combined = if (self.tail_k) |tk|
            try c.concat(&.{ tk, k_new }, 1)
        else
            k_new;

        const stride: usize = self.cfg.pool_stride;
        const comb_len: usize = self.tail_len + @as(usize, @intCast(s));
        const n_full: usize = comb_len / stride;
        const rem: usize = comb_len % stride;
        const full_tokens: usize = n_full * stride;

        var next_pooled_opt: ?ops.Array = null;
        if (n_full > 0) {
            const full_slice = if (rem == 0)
                combined
            else
                try c.sliceAxis(combined, 1, 0, @intCast(full_tokens));
            const new_pooled = try softmaxPoolCompress(&c, full_slice, q_hat, self.cfg.pool_stride);
            const merged = if (self.pooled_k) |old_pk|
                try c.concat(&.{ old_pk, new_pooled }, 1)
            else
                new_pooled;
            next_pooled_opt = try self.store.keep(merged);
        }
        errdefer if (next_pooled_opt) |np| self.store.drop(np);

        var next_tail_opt: ?ops.Array = null;
        if (rem > 0) {
            const rem_slice = if (n_full == 0)
                combined
            else
                try c.sliceAxis(combined, 1, @intCast(full_tokens), @intCast(comb_len));
            next_tail_opt = try self.store.keep(rem_slice);
        }

        // Commit state atomically after all fallible ops succeed.
        if (next_pooled_opt) |np| {
            if (self.pooled_k) |old_pk| self.store.drop(old_pk);
            self.pooled_k = np;
            self.num_pooled += n_full;
        }
        if (self.tail_k) |old_tk| self.store.drop(old_tk);
        self.tail_k = next_tail_opt;
        self.tail_len = rem;
        self.total_tokens += @as(usize, @intCast(s));
    }

    pub fn pooledKeys(self: *const Msa2IndexCache) ?ops.Array {
        return self.pooled_k;
    }

    pub fn tailKeys(self: *const Msa2IndexCache) ?ops.Array {
        return self.tail_k;
    }

    pub fn numPooled(self: *const Msa2IndexCache) usize {
        return self.num_pooled;
    }

    pub fn tailLen(self: *const Msa2IndexCache) usize {
        return self.tail_len;
    }

    pub fn totalTokens(self: *const Msa2IndexCache) usize {
        return self.total_tokens;
    }

    /// Returns all committed pooled keys plus, when `tail_len > 0`, a temporary pooled key
    /// compressed over the partial tail window without mutating cache state.
    pub fn pooledKeysWithFlushedTail(
        self: *const Msa2IndexCache,
        g: *ops.Graph,
        q_hat: ops.Array,
    ) !?ops.Array {
        var c = g.scope();
        defer c.deinit();

        if (self.tail_k) |tk| {
            const tail_pooled = try softmaxPoolCompress(&c, tk, q_hat, @intCast(self.tail_len));
            if (self.pooled_k) |pk| {
                return try g.keep(try c.concat(&.{ pk, tail_pooled }, 1));
            }
            return try g.keep(tail_pooled);
        }
        if (self.pooled_k) |pk| return try g.keep(pk);
        return null;
    }
};

// ── Eq. 5 & 8: Exp-Free Max-Max Multi-Head Block Scoring & Top-K Selection ──

pub const TopKResult = struct {
    /// Exp-free Max-Max block scores `[B, S_q, num_blocks]` (float32), `-inf` on future blocks.
    block_scores: ops.Array,
    /// Deterministic ascending-sorted selected block IDs `[B, S_q, k_eff]` (int32).
    /// Early prefill rows with fewer than `k_eff` visible blocks pad trailing slots with `INVALID_BLOCK_ID`.
    selected_blocks: ops.Array,
    /// Total candidate blocks covered by `pooled_k`.
    num_blocks: u32,
    /// Selected block count per query row (`min(cfg.top_k_blocks, max_visible_blocks)`).
    k_eff: u32,
};

/// Exp-free Max-Max multi-head block scoring & Top-K block selection (MSA2 Eq. 5 & 8).
/// Zero exponentials on inference.
/// - `q_idx`: `[B, H_I, S_q, d_I]`
/// - `pooled_k`: `[B, G, d_I]` where each block owns `P = block_size / pool_stride` pooled keys
/// - `q_start_pos`: absolute token position of query row `0` (row `r` is at `q_start_pos + r`).
pub fn indexScoreAndTopK(
    g: *ops.Graph,
    cfg: Msa2Config,
    q_idx: ops.Array,
    pooled_k: ops.Array,
    q_start_pos: u32,
) !TopKResult {
    try cfg.validate();

    const qsh = ops.shape(q_idx);
    const ksh = ops.shape(pooled_k);
    if (qsh.len != 4 or ksh.len != 3) return error.InvalidIndexerShape;

    const b = qsh[0];
    const h_i = qsh[1];
    const s_q = qsh[2];
    const d_i = qsh[3];
    const g_len = ksh[1];

    if (b <= 0 or s_q <= 0 or g_len <= 0) return error.InvalidIndexerShape;
    if (ksh[0] != b or ksh[2] != d_i) return error.InvalidIndexerShape;
    if (h_i != @as(c_int, @intCast(cfg.index_heads)) or d_i != @as(c_int, @intCast(cfg.index_head_dim))) {
        return error.InvalidIndexerShape;
    }

    var c = g.scope();
    defer c.deinit();

    const p: u32 = cfg.pooledKeysPerBlock();
    const g_u32: u32 = @intCast(g_len);
    const num_blocks_u32: u32 = (g_u32 + p - 1) / p;
    const num_blocks: c_int = @intCast(num_blocks_u32);
    const p_i: c_int = @intCast(p);

    const q_f32 = if (ops.dtype(q_idx) == .float32) q_idx else try c.astype(q_idx, .float32);
    const k_f32 = if (ops.dtype(pooled_k) == .float32) pooled_k else try c.astype(pooled_k, .float32);

    // logits = (q_idx @ pooled_k^T) / sqrt(d_I) -> [B, H_I, S_q, G] (exp-free).
    const k_t = try c.expandDims(try c.transpose(k_f32, &.{ 0, 2, 1 }), 1);
    const inv_sqrt_d: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d_i)));
    var logits = try c.mulScalar(try c.matmul(q_f32, k_t), inv_sqrt_d);

    const pad_g: u32 = num_blocks_u32 * p - g_u32;
    if (pad_g > 0) {
        const neg_inf_s = try c.scalar(-std.math.inf(f32), .float32);
        const pad = try c.full(&.{ b, h_i, s_q, @intCast(pad_g) }, neg_inf_s, .float32);
        logits = try c.concat(&.{ logits, pad }, 3);
    }

    // Max-Max reduction: max over intra-block pooled keys, then max over all H_I index heads.
    const by_block = try c.reshape(logits, &.{ b, h_i, s_q, num_blocks, p_i });
    const intra_max = try c.max(by_block, 4, false); // [B, H_I, S_q, num_blocks]
    const raw_scores = try c.max(intra_max, 1, false); // [B, S_q, num_blocks]

    // Causal visibility: block blk visible at pos iff blk * block_size <= pos.
    const blk_ids = try c.reshape(try c.arange(0, @floatFromInt(num_blocks_u32), 1.0, .int32), &.{ 1, 1, num_blocks });
    const blk_starts = try c.mul(blk_ids, try c.scalar(@floatFromInt(cfg.block_size), .int32));
    const q_offs = try c.arange(0, @floatFromInt(@as(u32, @intCast(s_q))), 1.0, .int32);
    const q_pos = try c.reshape(try c.add(q_offs, try c.scalar(@floatFromInt(q_start_pos), .int32)), &.{ 1, s_q, 1 });
    const q_pos_plus_one = try c.add(q_pos, try c.scalar(1.0, .int32));
    const visible_1 = try c.less(blk_starts, q_pos_plus_one); // [1, S_q, num_blocks]
    const visible = if (b == 1) visible_1 else try c.broadcast(visible_1, &.{ b, s_q, num_blocks });

    const neg_inf = try c.scalar(-std.math.inf(f32), .float32);
    const pos_inf = try c.scalar(std.math.inf(f32), .float32);
    const block_scores = try c.where(visible, raw_scores, neg_inf);

    // Pin visible sink blocks (0..sink_blocks) and local block (pos / block_size).
    const local_blks_1 = try localBlockIds(&c, q_start_pos, @intCast(s_q), cfg.block_size); // [1, S_q, 1]
    const is_local = try c.equal(blk_ids, local_blks_1);
    const is_sink = try c.less(blk_ids, try c.scalar(@floatFromInt(cfg.sink_blocks), .int32));

    const with_sink = try c.where(is_sink, pos_inf, block_scores);
    const with_forced = try c.where(is_local, pos_inf, with_sink);
    const sel_scores = try c.where(visible, with_forced, neg_inf);

    // Effective k: min(top_k_blocks, max visible blocks among the queries).
    const max_pos: u32 = q_start_pos + @as(u32, @intCast(s_q)) - 1;
    const max_visible: u32 = @min(num_blocks_u32, max_pos / cfg.block_size + 1);
    const k_eff_u32: u32 = @min(cfg.top_k_blocks, max_visible);
    const k_eff: c_int = @intCast(k_eff_u32);

    // Stable argsort on -sel_scores: forced (+inf -> -inf) first, then descending score,
    // ties broken deterministically to the lower block index, invisible (+inf) last.
    const order = try c.argsort(try c.neg(sel_scores), -1);
    const top_u32 = try c.sliceAxis(order, 2, 0, k_eff);
    const top_i32 = try c.astype(top_u32, .int32);

    // Map invisible picks (on early prefill rows) to INT_MAX before ascending sort, then to INVALID_BLOCK_ID.
    const picked_vis = try c.takeAlong(visible, top_i32, -1);
    const int_max = try c.scalar(@floatFromInt(std.math.maxInt(i32)), .int32);
    const masked_ids = try c.where(picked_vis, top_i32, int_max);
    const asc_order = try c.argsort(masked_ids, -1);
    const sorted_masked = try c.takeAlong(masked_ids, asc_order, -1);
    const invalid_s = try c.scalar(@floatFromInt(INVALID_BLOCK_ID), .int32);
    const is_sentinel = try c.equal(sorted_masked, int_max);
    const selected_blocks = try c.where(is_sentinel, invalid_s, sorted_masked);

    const out_scores = try g.keep(block_scores);
    errdefer g.drop(out_scores);
    const out_blocks = try g.keep(selected_blocks);

    return .{
        .block_scores = out_scores,
        .selected_blocks = out_blocks,
        .num_blocks = num_blocks_u32,
        .k_eff = k_eff_u32,
    };
}

/// Exact integer `local_b = (q_start_pos + r) / block_size` for `r in 0..s_q-1` as `[1, S_q, 1]` int32.
fn localBlockIds(g: *ops.Graph, q_start_pos: u32, s_q: usize, block_size: u32) !ops.Array {
    var c = g.scope();
    defer c.deinit();

    const buf = try g.a.alloc(i32, s_q);
    defer g.a.free(buf);
    for (buf, 0..) |*slot, r| {
        slot.* = @intCast((q_start_pos + @as(u32, @intCast(r))) / block_size);
    }
    return g.keep(try c.fromSlice(i32, buf, &.{ 1, @intCast(s_q), 1 }));
}

// ── Eq. 2 & 3: Shared-KV MQA Sparse Attention with Rotary-Free Value ──

/// Shared-KV MQA sparse attention with rotary-free value tail (MSA2 Eq. 2 & 3).
/// - `q`: `[B, H_q, S_q, d_h]`
/// - `kv_shared`: `[B, H_kv, L_kv, d_h]` (`k = kv_shared`, `v = kv_shared[:, :, :, rope_dim:]`)
/// - `selected_blocks`: `[B, S_q, k_eff]` (`i32` block IDs; `< 0` masked out)
/// - `q_start_pos`: absolute token position of query row `0`
/// - `scale_opt`: softmax scale (defaults to `1 / sqrt(d_h)` when null)
/// Output: `[B, H_q, S_q, d_v]` where `d_v = head_dim - rope_dim`, in `q`'s dtype.
pub fn sharedKvSparseAttention(
    g: *ops.Graph,
    cfg: Msa2Config,
    q: ops.Array,
    kv_shared: ops.Array,
    selected_blocks: ops.Array,
    q_start_pos: u32,
    scale_opt: ?f32,
) !ops.Array {
    var c = g.scope();
    defer c.deinit();

    try validateAttnInputs(cfg, q, kv_shared, selected_blocks);
    const s_q = ops.shape(q)[2];
    const scale = scale_opt orelse (1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim))));

    const out = if (s_q == 1)
        try sharedKvSparseDecode(&c, cfg, q, kv_shared, selected_blocks, q_start_pos, scale)
    else
        try sharedKvSparsePrefill(&c, cfg, q, kv_shared, selected_blocks, q_start_pos, scale);
    return g.keep(out);
}

/// Fast gather-decode path (`S_q == 1`): gathers only `k_eff * block_size` tokens per batch item
/// with zero full-`L_kv` dense mask allocation and broadcasts `H_kv = 1` across all `H_q` heads.
pub fn sharedKvSparseDecode(
    g: *ops.Graph,
    cfg: Msa2Config,
    q: ops.Array,
    kv_shared: ops.Array,
    selected_blocks: ops.Array,
    q_pos: u32,
    scale: f32,
) !ops.Array {
    var c = g.scope();
    defer c.deinit();

    try validateAttnInputs(cfg, q, kv_shared, selected_blocks);
    const qsh = ops.shape(q);
    if (qsh[2] != 1) return error.DecodeRequiresSingleQuery;

    const b = qsh[0];
    const h_q = qsh[1];
    const d_h = qsh[3];
    const kvsh = ops.shape(kv_shared);
    const h_kv = kvsh[1];
    const l_kv = kvsh[2];
    const k_eff = ops.shape(selected_blocks)[2];
    const bs: c_int = @intCast(cfg.block_size);
    const k_tok: c_int = k_eff * bs;
    const rope_dim: c_int = @intCast(cfg.rope_dim);
    const d_v: c_int = @intCast(cfg.valueDim());
    const gqa: c_int = @intCast(cfg.gqaRatio());

    const orig_dt = ops.dtype(q);
    const blks_raw = if (ops.dtype(selected_blocks) == .int32)
        selected_blocks
    else
        try c.astype(selected_blocks, .int32);
    const blks = try c.reshape(blks_raw, &.{ b, k_eff });

    const neg_one = try c.scalar(-1.0, .int32);
    const zero_i = try c.scalar(0.0, .int32);
    const valid_blk = try c.greater(blks, neg_one);
    const safe_blks = try c.where(valid_blk, blks, zero_i);

    const offs = try c.reshape(try c.arange(0, @floatFromInt(cfg.block_size), 1.0, .int32), &.{ 1, 1, bs });
    const blk_starts = try c.expandDims(try c.mul(safe_blks, try c.scalar(@floatFromInt(cfg.block_size), .int32)), 2);
    const tok_ids = try c.reshape(try c.add(blk_starts, offs), &.{ b, k_tok });
    const valid_blk_tok = try c.reshape(
        try c.broadcast(try c.expandDims(valid_blk, 2), &.{ b, k_eff, bs }),
        &.{ b, k_tok },
    );

    const in_bounds = try c.less(tok_ids, try c.scalar(@floatFromInt(l_kv), .int32));
    const causal_ok = try c.less(tok_ids, try c.scalar(@floatFromInt(q_pos + 1), .int32));
    const false_s = try c.fromSlice(bool, &.{false}, &.{1});
    const valid_tok = try c.where(valid_blk_tok, try c.where(in_bounds, causal_ok, false_s), false_s);
    const safe_tok_ids = try c.where(in_bounds, tok_ids, zero_i);

    // Gather ONLY the selected `k_tok` tokens from `kv_shared` [B, H_kv, L_kv, d_h].
    const kv_g = if (b == 1) blk: {
        const flat_ids = try c.reshape(safe_tok_ids, &.{k_tok});
        break :blk try c.take(kv_shared, flat_ids, 2); // [1, H_kv, k_tok, d_h]
    } else blk: {
        const kv_t = try c.reshape(try c.transpose(kv_shared, &.{ 0, 2, 1, 3 }), &.{ b * l_kv, h_kv, d_h });
        const b_offs = try c.reshape(
            try c.mul(try c.arange(0, @floatFromInt(b), 1.0, .int32), try c.scalar(@floatFromInt(l_kv), .int32)),
            &.{ b, 1 },
        );
        const flat_ids = try c.reshape(try c.add(safe_tok_ids, b_offs), &.{b * k_tok});
        const gathered = try c.take(kv_t, flat_ids, 0); // [B * k_tok, H_kv, d_h]
        break :blk try c.transpose(try c.reshape(gathered, &.{ b, k_tok, h_kv, d_h }), &.{ 0, 2, 1, 3 });
    };

    const q_f32 = if (orig_dt == .float32) q else try c.astype(q, .float32);
    const kv_f32 = if (ops.dtype(kv_g) == .float32) kv_g else try c.astype(kv_g, .float32);
    const v_f32 = try c.sliceAxis(kv_f32, 3, rope_dim, d_h); // rotary-free value tail [B, H_kv, k_tok, d_v]

    // 4D GEMM across all `gqa` query heads sharing the gathered KV head:
    // q_4d: [B, H_kv, gqa, d_h], k_t: [B, H_kv, d_h, k_tok] -> scores: [B, H_kv, gqa, k_tok].
    const q_4d = try c.reshape(q_f32, &.{ b, h_kv, gqa, d_h });
    const k_t = try c.transpose(kv_f32, &.{ 0, 1, 3, 2 });
    const scores = try c.mulScalar(try c.matmul(q_4d, k_t), scale);

    const mask = try c.reshape(valid_tok, &.{ b, 1, 1, k_tok });
    const neg_inf = try c.scalar(-std.math.inf(f32), .float32);
    const masked_scores = try c.where(mask, scores, neg_inf);
    const probs = try c.softmax(masked_scores, -1, true);

    // [B, H_kv, gqa, k_tok] @ [B, H_kv, k_tok, d_v] -> [B, H_kv, gqa, d_v] -> [B, H_q, 1, d_v].
    const out_4d = try c.matmul(probs, v_f32);
    const out_f32 = try c.reshape(out_4d, &.{ b, h_q, 1, d_v });
    const out = if (orig_dt == .float32) out_f32 else try c.astype(out_f32, orig_dt);
    return g.keep(out);
}

/// General / prefill gather-attention path (`S_q >= 1`): processes query rows in bounded chunks,
/// gathering only each row's selected blocks with intra-block causal masking and rotary-free V.
pub fn sharedKvSparsePrefill(
    g: *ops.Graph,
    cfg: Msa2Config,
    q: ops.Array,
    kv_shared: ops.Array,
    selected_blocks: ops.Array,
    q_start_pos: u32,
    scale: f32,
) !ops.Array {
    var c = g.scope();
    defer c.deinit();

    try validateAttnInputs(cfg, q, kv_shared, selected_blocks);
    const qsh = ops.shape(q);
    const s_q = qsh[2];
    const orig_dt = ops.dtype(q);

    if (s_q <= PREFILL_ROW_CHUNK) {
        const res = try sparsePrefillChunk(&c, cfg, q, kv_shared, selected_blocks, q_start_pos, scale);
        return g.keep(if (orig_dt == .float32) res else try c.astype(res, orig_dt));
    }

    var parts = std.ArrayList(ops.Array).empty;
    defer parts.deinit(g.a);

    var r0: c_int = 0;
    while (r0 < s_q) : (r0 += PREFILL_ROW_CHUNK) {
        const r1: c_int = @min(r0 + PREFILL_ROW_CHUNK, s_q);
        const q_chunk = try c.sliceAxis(q, 2, r0, r1);
        const b_chunk = try c.sliceAxis(selected_blocks, 1, r0, r1);
        const chunk_pos: u32 = q_start_pos + @as(u32, @intCast(r0));
        const o_chunk = try sparsePrefillChunk(&c, cfg, q_chunk, kv_shared, b_chunk, chunk_pos, scale);
        try parts.append(g.a, o_chunk);
    }

    const cat_f32 = try c.concat(parts.items, 2);
    return g.keep(if (orig_dt == .float32) cat_f32 else try c.astype(cat_f32, orig_dt));
}

fn sparsePrefillChunk(
    g: *ops.Graph,
    cfg: Msa2Config,
    q: ops.Array,
    kv_shared: ops.Array,
    selected_blocks: ops.Array,
    q_start_pos: u32,
    scale: f32,
) !ops.Array {
    var c = g.scope();
    defer c.deinit();

    const qsh = ops.shape(q);
    const b = qsh[0];
    const h_q = qsh[1];
    const s = qsh[2];
    const d_h = qsh[3];
    const kvsh = ops.shape(kv_shared);
    const h_kv = kvsh[1];
    const l_kv = kvsh[2];
    const k_eff = ops.shape(selected_blocks)[2];
    const bs: c_int = @intCast(cfg.block_size);
    const k_tok: c_int = k_eff * bs;
    const rope_dim: c_int = @intCast(cfg.rope_dim);
    const d_v: c_int = @intCast(cfg.valueDim());
    const gqa: c_int = @intCast(cfg.gqaRatio());

    const blks = if (ops.dtype(selected_blocks) == .int32)
        selected_blocks
    else
        try c.astype(selected_blocks, .int32);

    const neg_one = try c.scalar(-1.0, .int32);
    const zero_i = try c.scalar(0.0, .int32);
    const valid_blk = try c.greater(blks, neg_one); // [B, S, k_eff]
    const safe_blks = try c.where(valid_blk, blks, zero_i);

    const offs = try c.reshape(try c.arange(0, @floatFromInt(cfg.block_size), 1.0, .int32), &.{ 1, 1, 1, bs });
    const blk_starts = try c.expandDims(try c.mul(safe_blks, try c.scalar(@floatFromInt(cfg.block_size), .int32)), 3);
    const tok_ids = try c.reshape(try c.add(blk_starts, offs), &.{ b, s, k_tok });
    const valid_blk_tok = try c.reshape(
        try c.broadcast(try c.expandDims(valid_blk, 3), &.{ b, s, k_eff, bs }),
        &.{ b, s, k_tok },
    );

    const q_pos = try c.reshape(
        try c.add(try c.arange(0, @floatFromInt(s), 1.0, .int32), try c.scalar(@floatFromInt(q_start_pos), .int32)),
        &.{ 1, s, 1 },
    );
    const in_bounds = try c.less(tok_ids, try c.scalar(@floatFromInt(l_kv), .int32));
    const causal_ok = try c.less(tok_ids, try c.add(q_pos, try c.scalar(1.0, .int32)));
    const false_s = try c.fromSlice(bool, &.{false}, &.{1});
    const valid_tok = try c.where(valid_blk_tok, try c.where(in_bounds, causal_ok, false_s), false_s);
    const safe_tok_ids = try c.where(in_bounds, tok_ids, zero_i);

    // Gather per-row selected blocks -> [B, H_kv, S, k_tok, d_h].
    const kv_g = if (b == 1) blk: {
        const flat_ids = try c.reshape(safe_tok_ids, &.{s * k_tok});
        const taken = try c.take(kv_shared, flat_ids, 2); // [1, H_kv, S * k_tok, d_h]
        break :blk try c.reshape(taken, &.{ 1, h_kv, s, k_tok, d_h });
    } else blk: {
        const kv_t = try c.reshape(try c.transpose(kv_shared, &.{ 0, 2, 1, 3 }), &.{ b * l_kv, h_kv, d_h });
        const b_offs = try c.reshape(
            try c.mul(try c.arange(0, @floatFromInt(b), 1.0, .int32), try c.scalar(@floatFromInt(l_kv), .int32)),
            &.{ b, 1, 1 },
        );
        const flat_ids = try c.reshape(try c.add(safe_tok_ids, b_offs), &.{b * s * k_tok});
        const taken = try c.take(kv_t, flat_ids, 0); // [B * S * k_tok, H_kv, d_h]
        break :blk try c.transpose(try c.reshape(taken, &.{ b, s, k_tok, h_kv, d_h }), &.{ 0, 3, 1, 2, 4 });
    };

    const q_f32 = if (ops.dtype(q) == .float32) q else try c.astype(q, .float32);
    const kv_f32 = if (ops.dtype(kv_g) == .float32) kv_g else try c.astype(kv_g, .float32);
    const v_f32 = try c.sliceAxis(kv_f32, 4, rope_dim, d_h); // [B, H_kv, S, k_tok, d_v]

    // Batched 5D GEMM: [B, H_kv, S, gqa, d_h] @ [B, H_kv, S, d_h, k_tok] -> [B, H_kv, S, gqa, k_tok].
    const q_5d = try c.transpose(try c.reshape(q_f32, &.{ b, h_kv, gqa, s, d_h }), &.{ 0, 1, 3, 2, 4 });
    const k_5d_t = try c.transpose(kv_f32, &.{ 0, 1, 2, 4, 3 });
    const scores = try c.mulScalar(try c.matmul(q_5d, k_5d_t), scale);

    const mask = try c.reshape(valid_tok, &.{ b, 1, s, 1, k_tok });
    const neg_inf = try c.scalar(-std.math.inf(f32), .float32);
    const masked_scores = try c.where(mask, scores, neg_inf);
    const probs = try c.softmax(masked_scores, -1, true);

    // [B, H_kv, S, gqa, k_tok] @ [B, H_kv, S, k_tok, d_v] -> [B, H_kv, S, gqa, d_v].
    const out_5d = try c.matmul(probs, v_f32);
    const out_4d = try c.reshape(try c.transpose(out_5d, &.{ 0, 1, 3, 2, 4 }), &.{ b, h_q, s, d_v });
    return g.keep(out_4d);
}

fn validateAttnInputs(
    cfg: Msa2Config,
    q: ops.Array,
    kv_shared: ops.Array,
    selected_blocks: ops.Array,
) !void {
    try cfg.validate();
    const qsh = ops.shape(q);
    const kvsh = ops.shape(kv_shared);
    const bsh = ops.shape(selected_blocks);
    if (qsh.len != 4 or kvsh.len != 4 or bsh.len != 3) return error.InvalidAttentionShape;
    const b = qsh[0];
    if (b <= 0 or qsh[2] <= 0 or kvsh[2] <= 0 or bsh[2] <= 0) return error.InvalidAttentionShape;
    if (kvsh[0] != b or bsh[0] != b or bsh[1] != qsh[2]) return error.InvalidAttentionShape;
    if (qsh[1] != @as(c_int, @intCast(cfg.num_heads))) return error.InvalidAttentionShape;
    if (kvsh[1] != @as(c_int, @intCast(cfg.num_kv_heads))) return error.InvalidAttentionShape;
    if (qsh[3] != @as(c_int, @intCast(cfg.head_dim)) or kvsh[3] != @as(c_int, @intCast(cfg.head_dim))) {
        return error.InvalidAttentionShape;
    }
}

// ── Eq. 3 / Fig. 1: 2-Layer Lookahead Schedule ──

/// Where layer `n`'s indexer obtains its input hidden state.
pub const IndexerInputSource = union(enum) {
    /// Layers `0 .. lookahead_layers - 1`: run indexer inline on the layer's own input `x_n`.
    own_layer_input,
    /// Layer `n >= lookahead_layers`: run layer `n`'s indexer on the detached pre-MoE residual
    /// `x'_{source_layer}` immediately after `source_layer`'s attention (`source_layer = n - lookahead_layers`).
    pre_moe_residual: u32,
};

pub const RingSlotState = enum {
    empty,
    published,
    prefetch_submitted,
};

/// Read-only view of an active lookahead ring slot (for `MFlashStore` prefetch submission).
pub const LookaheadEntry = struct {
    target_layer: u32,
    source_layer: u32,
    selected_blocks: ?ops.Array = null,
    host_block_ids: []const i32 = &.{},
    state: RingSlotState,
};

/// Owned payload returned when layer `n` consumes its precomputed lookahead Top-K block IDs.
pub const ConsumedLookahead = struct {
    target_layer: u32,
    source_layer: u32,
    selected_blocks: ?ops.Array = null,
    host_block_ids: []i32 = &.{},
    prefetch_submitted: bool = false,

    pub fn deinit(self: *ConsumedLookahead, allocator: std.mem.Allocator) void {
        if (self.host_block_ids.len > 0) allocator.free(self.host_block_ids);
        self.host_block_ids = &.{};
    }
};

const RingSlot = struct {
    state: RingSlotState = .empty,
    target_layer: u32 = 0,
    source_layer: u32 = 0,
    selected_blocks: ?ops.Array = null,
    host_block_ids: []i32 = &.{},
};

/// 2-layer lookahead ring schedule (MSA2 Eq. 3 / Fig. 1):
/// - Layers `0 .. lookahead_layers - 1` run their indexer inline on their own layer input.
/// - Immediately after layer `m`'s attention (pre-MoE residual `x'_m`), if `target = m + lookahead_layers < num_layers`,
///   layer `target`'s indexer runs on detached `x'_m` and publishes its Top-K block IDs into the ring.
/// - Before layer `m + 1` runs, `MFlashStore` inspects `prefetchTargetBeforeLayer(m + 1)` and submits
///   async 4 KiB NVMe prefetch reads for `target`'s misses, overlapping SSD I/O with layer `m + 1`.
/// - When layer `target` starts attention, it calls `consumeLookahead(target)` and frees the ring slot.
pub const Msa2LookaheadSchedule = struct {
    allocator: std.mem.Allocator,
    num_layers: u32,
    lookahead_layers: u32,
    ring: []RingSlot,
    active_count: usize = 0,

    pub fn init(allocator: std.mem.Allocator, num_layers: u32, lookahead_layers: u32) !Msa2LookaheadSchedule {
        if (num_layers == 0) return error.InvalidLayerCount;
        const cap: usize = @as(usize, lookahead_layers) + 1;
        const ring = try allocator.alloc(RingSlot, cap);
        @memset(ring, .{});
        return .{
            .allocator = allocator,
            .num_layers = num_layers,
            .lookahead_layers = lookahead_layers,
            .ring = ring,
        };
    }

    pub fn deinit(self: *Msa2LookaheadSchedule) void {
        self.reset();
        self.allocator.free(self.ring);
        self.ring = &.{};
    }

    pub fn reset(self: *Msa2LookaheadSchedule) void {
        for (self.ring) |*slot| {
            if (slot.host_block_ids.len > 0) self.allocator.free(slot.host_block_ids);
            slot.* = .{};
        }
        self.active_count = 0;
    }

    /// Which input drives `layer`'s indexer.
    pub fn indexerSourceFor(self: *const Msa2LookaheadSchedule, layer: u32) !IndexerInputSource {
        if (layer >= self.num_layers) return error.LayerOutOfRange;
        if (self.lookahead_layers == 0 or layer < self.lookahead_layers) {
            return .own_layer_input;
        }
        return .{ .pre_moe_residual = layer - self.lookahead_layers };
    }

    /// Which downstream layer's indexer should run immediately after `completed_attn_layer`'s
    /// attention using its detached pre-MoE residual `x'_{completed_attn_layer}`, or `null`
    /// for the final `lookahead_layers` layers.
    pub fn lookaheadTargetAfterAttention(self: *const Msa2LookaheadSchedule, completed_attn_layer: u32) ?u32 {
        if (self.lookahead_layers == 0 or completed_attn_layer >= self.num_layers) return null;
        const target: u64 = @as(u64, completed_attn_layer) + self.lookahead_layers;
        if (target >= self.num_layers) return null;
        return @intCast(target);
    }

    /// Returns the published target layer ready for `MFlashStore` async prefetch submission
    /// right before `upcoming_layer` begins (for `lookahead_layers == 2`, before layer `n - 1`
    /// runs this returns layer `n`, published right after layer `n - 2`'s attention).
    pub fn prefetchTargetBeforeLayer(self: *const Msa2LookaheadSchedule, upcoming_layer: u32) ?u32 {
        if (self.lookahead_layers == 0 or upcoming_layer == 0 or upcoming_layer >= self.num_layers) return null;
        const target: u64 = @as(u64, upcoming_layer) + self.lookahead_layers - 1;
        if (target >= self.num_layers) return null;
        const t: u32 = @intCast(target);
        const slot = &self.ring[self.slotIndex(t)];
        if (slot.state == .published and slot.target_layer == t) return t;
        return null;
    }

    /// Publish Top-K block IDs computed from `source_layer`'s detached pre-MoE residual `x'_{source_layer}`
    /// for target layer `source_layer + lookahead_layers`. Returns `target_layer`.
    pub fn publishLookahead(
        self: *Msa2LookaheadSchedule,
        source_layer: u32,
        selected_blocks: ?ops.Array,
        host_block_ids: []const i32,
    ) !u32 {
        const target_layer = self.lookaheadTargetAfterAttention(source_layer) orelse return error.NoLookaheadTarget;
        const slot = &self.ring[self.slotIndex(target_layer)];
        if (slot.state != .empty) return error.RingSlotOccupied;

        const owned_ids: []i32 = if (host_block_ids.len > 0)
            try self.allocator.dupe(i32, host_block_ids)
        else
            &.{};

        slot.* = .{
            .state = .published,
            .target_layer = target_layer,
            .source_layer = source_layer,
            .selected_blocks = selected_blocks,
            .host_block_ids = owned_ids,
        };
        self.active_count += 1;
        return target_layer;
    }

    /// Inspect an active ring slot for `target_layer` (e.g. to feed `MFlashStore.submitLayerPrefetch`).
    pub fn peekPublished(self: *const Msa2LookaheadSchedule, target_layer: u32) ?LookaheadEntry {
        if (target_layer >= self.num_layers) return null;
        const slot = &self.ring[self.slotIndex(target_layer)];
        if (slot.state == .empty or slot.target_layer != target_layer) return null;
        return .{
            .target_layer = slot.target_layer,
            .source_layer = slot.source_layer,
            .selected_blocks = slot.selected_blocks,
            .host_block_ids = slot.host_block_ids,
            .state = slot.state,
        };
    }

    /// Record that `MFlashStore` async prefetch has been submitted for `target_layer`.
    pub fn markPrefetchSubmitted(self: *Msa2LookaheadSchedule, target_layer: u32) !void {
        if (target_layer >= self.num_layers) return error.LayerOutOfRange;
        const slot = &self.ring[self.slotIndex(target_layer)];
        if (slot.state != .published or slot.target_layer != target_layer) {
            return error.LookaheadNotPublished;
        }
        slot.state = .prefetch_submitted;
    }

    pub fn hasReadyTopK(self: *const Msa2LookaheadSchedule, layer: u32) bool {
        return self.peekPublished(layer) != null;
    }

    /// Consume layer `layer`'s precomputed lookahead Top-K block IDs and release its ring slot.
    pub fn consumeLookahead(self: *Msa2LookaheadSchedule, layer: u32) !ConsumedLookahead {
        if (layer >= self.num_layers) return error.LayerOutOfRange;
        if (self.lookahead_layers == 0 or layer < self.lookahead_layers) return error.LayerUsesOwnInput;
        const slot = &self.ring[self.slotIndex(layer)];
        if (slot.state == .empty or slot.target_layer != layer) return error.LookaheadMissing;

        const out = ConsumedLookahead{
            .target_layer = slot.target_layer,
            .source_layer = slot.source_layer,
            .selected_blocks = slot.selected_blocks,
            .host_block_ids = slot.host_block_ids,
            .prefetch_submitted = slot.state == .prefetch_submitted,
        };
        slot.* = .{};
        self.active_count -= 1;
        return out;
    }

    pub fn activeCount(self: *const Msa2LookaheadSchedule) usize {
        return self.active_count;
    }

    fn slotIndex(self: *const Msa2LookaheadSchedule, target_layer: u32) usize {
        return @as(usize, target_layer) % self.ring.len;
    }
};

// ── Universal Training-Free MSA2-GQA Sparse Attention (All Models) ──

/// Test seam overriding `MLX_SERVE_MSA2_BUDGET`; null reads the environment variable.
pub var universal_budget_override: ?u32 = null;

/// Default block geometry for universal training-free MSA2-GQA on standard GQA/MQA models.
pub const UNIVERSAL_BLOCK_SIZE: u32 = 16;
pub const UNIVERSAL_POOL_STRIDE: u32 = 4;
pub const UNIVERSAL_SINK_BLOCKS: u32 = 4;
pub const UNIVERSAL_LOCAL_BLOCKS: u32 = 16;

/// Active universal MSA2 token budget (`0` = disabled; `> 0` engages on all GQA/MQA models
/// once `kv_len > budget`). Configured via `--msa2-budget <tokens>` or `MLX_SERVE_MSA2_BUDGET`.
pub fn universalBudget() u32 {
    if (universal_budget_override) |v| return v;
    const raw = env.span(.MLX_SERVE_MSA2_BUDGET) orelse return 0;
    if (std.mem.eql(u8, raw, "0") or std.mem.eql(u8, raw, "off")) return 0;
    return std.fmt.parseInt(u32, raw, 10) catch 0;
}

/// Optional per-layer cached 4x Softmax-Pooled historical key index (`KVCacheEntry` fields).
/// Eliminates redundant O(L_kv) pooling during decode — only newly completed 16-token blocks
/// are pooled and appended (0 pooling work on 15 of every 16 decode tokens).
pub const Msa2KeyIndexSlot = struct {
    k_bar: *mlx.mlx_array,
    pooled_tokens: *usize,
    /// Optional live NVMe KV block pager (null when `--mflash-kv-ram` is 0/off).
    pager: ?*mflash_pager.MFlashKvPager = null,
    history_id: u32 = 0,
    layer: u16 = 0,
    next_prefetch_layer: ?u16 = null,
    spilled_blocks: ?*u32 = null,
    block_tokens_out: ?*u32 = null,
    /// Absolute token offset of row 0 in `k`/`v` (nonzero after `KVCache.shedColdRows`).
    kv_base_tokens: usize = 0,
    /// Logical total KV token count (0 infers `kv_base_tokens + k.shape[2]`).
    total_kv_tokens: usize = 0,
};

/// Compute 4x norm-saliency Softmax Pool over a key slice `[B, H_kv, len, D]` and return
/// pooled keys `[B, H_kv, len / pool_stride, D]` in the input's native dtype (`bf16`/`f16`/`f32`).
fn poolKeySlice(g: *ops.Graph, k_slice: ops.Array, pool_stride: c_int) !ops.Array {
    var sc = g.scope();
    defer sc.deinit();

    const sh = ops.shape(k_slice);
    const b = sh[0];
    const h_kv = sh[1];
    const len = sh[2];
    const d = sh[3];
    const orig_dt = ops.dtype(k_slice);
    const n_pooled: c_int = @divExact(len, pool_stride);

    const k_f32 = if (orig_dt == .float32) k_slice else try sc.astype(k_slice, .float32);
    const k_win = try sc.reshape(k_f32, &.{ b, h_kv, n_pooled, pool_stride, d });
    const k_sq = try sc.sum(try sc.mul(k_win, k_win), -1, true);
    const eps_s = try sc.scalar(@as(f32, 1e-6), .float32);
    const k_norm = try sc.sqrt(try sc.add(k_sq, eps_s));
    const inv_sqrt_d = try sc.scalar(@as(f32, 1.0 / @sqrt(@as(f32, @floatFromInt(d)))), .float32);
    const w_pool = try sc.softmax(try sc.mul(k_norm, inv_sqrt_d), -2, true);
    const k_bar_f32 = try sc.sum(try sc.mul(w_pool, k_win), -2, false);
    const k_bar = if (orig_dt == .float32) k_bar_f32 else try sc.astype(k_bar_f32, orig_dt);
    return g.keep(k_bar);
}

/// Training-free MSA2-GQA sparse attention for ANY standard separate-K/V GQA or MQA model:
///   - `q`: `[B, H_q, S_q, D]`
///   - `k`: `[B, H_kv, L_kv, D]`
///   - `v`: `[B, H_kv, L_kv, D_v]`
///
/// Stateless wrapper (recomputes pooled historical keys on every call). Callers with a
/// persistent `KVCache` should prefer `gqaSparseAttentionWithCache` for O(1)-amortized pooling.
pub fn gqaSparseAttention(
    g: *ops.Graph,
    q: ops.Array,
    k: ops.Array,
    v: ops.Array,
    scale: f32,
    budget_tokens: u32,
    block_size: u32,
    pool_stride: u32,
    sink_blocks: u32,
    local_blocks: u32,
) !ops.Array {
    return gqaSparseAttentionWithCache(g, q, k, v, scale, budget_tokens, block_size, pool_stride, sink_blocks, local_blocks, null);
}

/// Training-free MSA2-GQA sparse attention with optional incremental `bf16` pooled-key caching.
///
/// When `budget_tokens == 0`, `L_kv <= budget_tokens`, or `S_q > local_len`, executes exact
/// full SDPA with zero overhead. Otherwise summarizes historical 16-token blocks via cached 4x
/// norm-saliency Softmax Pool in native dtype (`bf16`), scores blocks in native dtype with
/// exp-free Max-Max across each KV head's query group (MSA2 Eq. 5 & 8), pins sink and trailing
/// local blocks, gathers only the top-k selected blocks (`<= budget_tokens`), and runs exact
/// SDPA over the compact KV subset.
pub fn gqaSparseAttentionWithCache(
    g: *ops.Graph,
    q: ops.Array,
    k: ops.Array,
    v: ops.Array,
    scale: f32,
    budget_tokens: u32,
    block_size: u32,
    pool_stride: u32,
    sink_blocks: u32,
    local_blocks: u32,
    index_slot: ?Msa2KeyIndexSlot,
) !ops.Array {
    var sc = g.scope();
    defer sc.deinit();

    const qsh = ops.shape(q);
    const ksh = ops.shape(k);
    const vsh = ops.shape(v);
    if (qsh.len != 4 or ksh.len != 4 or vsh.len != 4) return error.InvalidRank;
    const b = qsh[0];
    const h_q = qsh[1];
    const s_q = qsh[2];
    const d = qsh[3];
    const h_kv = ksh[1];
    const k_local_len = ksh[2];
    const d_v = vsh[3];
    if (ksh[0] != b or vsh[0] != b or vsh[1] != h_kv or vsh[2] != k_local_len or ksh[3] != d) {
        return error.ShapeMismatch;
    }
    const kv_base: usize = if (index_slot) |sl| sl.kv_base_tokens else 0;
    const l_kv: c_int = if (index_slot) |sl|
        (if (sl.total_kv_tokens > 0) @intCast(sl.total_kv_tokens) else k_local_len + @as(c_int, @intCast(kv_base)))
    else
        k_local_len;
    if (h_kv <= 0 or @mod(h_q, h_kv) != 0) return error.ShapeMismatch;
    if (block_size == 0 or pool_stride == 0 or block_size % pool_stride != 0) return error.InvalidConfig;

    const sdpa_mask: ops.Mask = if (s_q > 1) .causal else .none;
    if (budget_tokens == 0 or l_kv <= @as(c_int, @intCast(budget_tokens))) {
        return g.keep(try sc.sdpa(q, k, v, scale, sdpa_mask));
    }

    const bs: c_int = @intCast(block_size);
    const ps: c_int = @intCast(pool_stride);
    const ppb: c_int = @divExact(bs, ps);
    const num_full_blocks: c_int = @divTrunc(l_kv, bs);
    const full_len: c_int = num_full_blocks * bs;
    const local_base: c_int = @min(l_kv, @as(c_int, @intCast(local_blocks)) * bs);
    const hist_len: c_int = @divTrunc(l_kv - local_base, bs) * bs;
    const local_len: c_int = l_kv - hist_len;
    if (hist_len <= 0 or s_q > local_len) {
        return g.keep(try sc.sdpa(q, k, v, scale, sdpa_mask));
    }

    const num_hist_blocks: c_int = @divExact(hist_len, bs);
    const avail_hist_tokens: u32 = budget_tokens -| @as(u32, @intCast(local_len));
    const k_keep_u32: u32 = @min(@as(u32, @intCast(num_hist_blocks)), avail_hist_tokens / block_size);
    if (k_keep_u32 == 0 or @as(c_int, @intCast(k_keep_u32)) >= num_hist_blocks) {
        return g.keep(try sc.sdpa(q, k, v, scale, sdpa_mask));
    }
    const k_keep: c_int = @intCast(k_keep_u32);
    const group: c_int = @divExact(h_q, h_kv);
    const k_dt = ops.dtype(k);
    const full_len_usize: usize = @intCast(full_len);

    // 1. Cached incremental 4x norm-saliency Softmax Pool over all complete blocks `[0..full_len)` in native dtype.
    // Sharing `full_len` across both decode (fused Metal) and verify/fallback paths prevents cache thrash.
    var k_bar_full: ops.Array = .{ .ctx = null };
    if (index_slot) |slot| {
        const prev_tok = slot.pooled_tokens.*;
        const cache_usable = slot.k_bar.ctx != null and
            prev_tok > 0 and
            prev_tok <= full_len_usize and
            prev_tok % pool_stride == 0 and
            ops.dtype(slot.k_bar.*) == k_dt and
            blk: {
                const csh = ops.shape(slot.k_bar.*);
                break :blk csh.len == 4 and csh[0] == b and csh[1] == h_kv and
                    csh[2] == @as(c_int, @intCast(prev_tok / pool_stride)) and csh[3] == d;
            };
        if (cache_usable and prev_tok == full_len_usize) {
            // Fast path (15 of every 16 decode tokens): zero pooling, zero copy.
            k_bar_full = slot.k_bar.*;
        } else if (cache_usable) {
            // Incremental append: pool ONLY newly completed blocks (honoring `kv_base` if cold rows were shed).
            const rel_start: c_int = @intCast(prev_tok - kv_base);
            const rel_end: c_int = @intCast(full_len_usize - kv_base);
            const k_delta = try sc.sliceAxis(k, 2, rel_start, rel_end);
            const delta_bar = try poolKeySlice(&sc, k_delta, ps);
            const merged = try sc.concat(&.{ slot.k_bar.*, delta_bar }, 2);
            try mlx.check(mlx.mlx_array_set(slot.k_bar, merged));
            slot.pooled_tokens.* = full_len_usize;
            k_bar_full = merged;
        } else {
            // Cold build: pool all complete blocks once and persist in native dtype.
            const k_all_blk = try sc.sliceAxis(k, 2, 0, @intCast(full_len_usize - kv_base));
            const fresh = try poolKeySlice(&sc, k_all_blk, ps);
            try mlx.check(mlx.mlx_array_set(slot.k_bar, fresh));
            slot.pooled_tokens.* = full_len_usize;
            k_bar_full = fresh;
        }
    } else {
        const k_all_blk = try sc.sliceAxis(k, 2, 0, full_len);
        k_bar_full = try poolKeySlice(&sc, k_all_blk, ps);
    }

    // 2. Fused zero-copy Metal decode fast path (`B=1, S_q=1, D=256, bf16`):
    //    Uses `qsaSelectTopBlocks` (1 radix-select dispatch, born sorted) + `sparse_block.decode.attend`
    //    (reads selected blocks + incomplete tail directly out of `k`/`v` — zero `take`, zero `concat`, zero KV copy).
    const kb_u32: u32 = @min(@as(u32, @intCast(num_full_blocks)), budget_tokens / block_size);
    const kb: c_int = @intCast(kb_u32);
    if (b == 1 and s_q == 1 and d == 256 and d_v == 256 and
        k_dt == .bfloat16 and ops.dtype(q) == .bfloat16 and ops.dtype(v) == .bfloat16 and
        kb >= 8 and kb < num_full_blocks and @rem(32, bs) == 0)
    {
        const q_grp = try sc.reshape(q, &.{ 1, h_kv, group, 256 });
        const k_bar_t = try sc.transpose(k_bar_full, &.{ 0, 1, 3, 2 });
        const raw_scores = try sc.matmul(q_grp, k_bar_t); // [1, h_kv, group, num_full_blocks * ppb] bf16
        const blk_view = try sc.reshape(raw_scores, &.{ 1, h_q, num_full_blocks, ppb });
        const max_in_blk = try sc.max(blk_view, -1, false); // [1, h_q, num_full_blocks]
        const blk_scores_bf16 = try sc.max(max_in_blk, -2, true); // [1, 1, num_full_blocks] (MSA2 Eq. 8 Max-Max)
        var blk_scores = try sc.astype(blk_scores_bf16, .float32);

        const sink_eff_u32: u32 = @min(sink_blocks, kb_u32);
        const local_eff_u32: u32 = @min(local_blocks, kb_u32 - sink_eff_u32);
        if (sink_eff_u32 > 0 or local_eff_u32 > 0) {
            const b_idx = try sc.reshape(try sc.arange(0, @floatFromInt(num_full_blocks), 1, .int32), &.{ 1, 1, num_full_blocks });
            const big = try sc.scalar(@as(f32, 1e9), .float32);
            if (sink_eff_u32 > 0) {
                const sink_c = try sc.fromSlice(i32, &.{@as(i32, @intCast(sink_eff_u32))}, &.{ 1, 1, 1 });
                blk_scores = try sc.where(try sc.less(b_idx, sink_c), big, blk_scores);
            }
            if (local_eff_u32 > 0) {
                const local_start: i32 = num_full_blocks - @as(i32, @intCast(local_eff_u32));
                const loc_c = try sc.fromSlice(i32, &.{local_start}, &.{ 1, 1, 1 });
                blk_scores = try sc.where(try sc.less(b_idx, loc_c), blk_scores, big);
            }
        }

        const bounds = try sc.fromSlice(i32, &.{num_full_blocks}, &.{1});
        if (try sparse_select.qsaSelectTopBlocks(sc.s, blk_scores, bounds, kb)) |picks_raw| {
            const picks = try sc.adopt(picks_raw);
            if (index_slot) |slot| {
                if (slot.pager) |pager| {
                    var local_spilled: u32 = if (slot.spilled_blocks) |sp| sp.* else 0;
                    var local_bt: u32 = if (slot.block_tokens_out) |bt| bt.* else block_size;
                    if (try mflash_pager.attendPagedSelection(
                        pager,
                        slot.history_id,
                        slot.layer,
                        slot.next_prefetch_layer,
                        q,
                        k,
                        v,
                        picks,
                        bs,
                        scale,
                        kv_base,
                        &local_spilled,
                        &local_bt,
                        sc.s,
                    )) |paged_out| {
                        if (slot.spilled_blocks) |sp| sp.* = local_spilled;
                        if (slot.block_tokens_out) |bt| bt.* = local_bt;
                        return g.adopt(paged_out);
                    }
                }
            }
            if (try sparse_decode.attend(sc.s, q, k, v, picks, bs, scale)) |fused_raw| {
                return g.adopt(fused_raw);
            }
        }
    }

    // 3. General fallback path (any head_dim, any dtype, S_q > 1 verify, B > 1, or CPU).
    const k_hist = try sc.sliceAxis(k, 2, 0, hist_len);
    const v_hist = try sc.sliceAxis(v, 2, 0, hist_len);
    const k_local = try sc.sliceAxis(k, 2, hist_len, l_kv);
    const v_local = try sc.sliceAxis(v, 2, hist_len, l_kv);
    const k_bar = if (hist_len == full_len)
        k_bar_full
    else
        try sc.sliceAxis(k_bar_full, 2, 0, num_hist_blocks * ppb);

    // Exp-free Max-Max multi-head block scoring in native dtype (MSA2 Eq. 5 & 8).
    const q_score = if (ops.dtype(q) == k_dt) q else try sc.astype(q, k_dt);
    const q_grp = try sc.reshape(q_score, &.{ b, h_kv, group * s_q, d });
    const k_bar_t = try sc.transpose(k_bar, &.{ 0, 1, 3, 2 }); // [B, H_kv, D, num_pooled]
    const raw_scores = try sc.matmul(q_grp, k_bar_t);
    const blk_view = try sc.reshape(raw_scores, &.{ b, h_kv, group * s_q, num_hist_blocks, ppb });
    const max_in_blk = try sc.max(blk_view, -1, false);
    const blk_scores_raw = try sc.max(max_in_blk, -2, false); // [B, H_kv, num_hist_blocks]
    var blk_scores = if (ops.dtype(blk_scores_raw) == .float32) blk_scores_raw else try sc.astype(blk_scores_raw, .float32);

    // Pin leading sink blocks so they always survive Top-K.
    const sink_eff: c_int = @intCast(@min(sink_blocks, k_keep_u32));
    if (sink_eff > 0) {
        const b_idx = try sc.arange(0, @floatFromInt(num_hist_blocks), 1, .int32);
        const sink_c = try sc.fromSlice(i32, &.{sink_eff}, &.{1});
        const is_sink = try sc.less(b_idx, sink_c);
        const big = try sc.scalar(@as(f32, 1e9), .float32);
        blk_scores = try sc.where(is_sink, big, blk_scores);
    }

    // 5. Select Top-k historical blocks per (batch, kv_head) and restore chronological order.
    const neg_scores = try sc.neg(blk_scores);
    const order = try sc.argsort(neg_scores, -1);
    const top_unsorted = try sc.sliceAxis(order, 2, 0, k_keep); // [B, H_kv, k_keep]
    // Re-sort selected block IDs ascending for temporal order & coalesced memory gathers.
    const top_i32 = if (ops.dtype(top_unsorted) == .int32) top_unsorted else try sc.astype(top_unsorted, .int32);
    const sort_perm = try sc.argsort(top_i32, -1);
    const bh = b * h_kv;
    const top_flat = try sc.reshape(top_i32, &.{ bh, k_keep });
    const perm_flat = try sc.reshape(sort_perm, &.{ bh, k_keep });
    const row_base_k = try sc.mul(try sc.reshape(try sc.arange(0, @floatFromInt(bh), 1, .int32), &.{ bh, 1 }), try sc.fromSlice(i32, &.{k_keep}, &.{1}));
    const top_sorted = try sc.reshape(try sc.take(try sc.reshape(top_flat, &.{bh * k_keep}), try sc.reshape(try sc.add(perm_flat, row_base_k), &.{bh * k_keep}), 0), &.{ bh, k_keep });

    // 6. Gather selected historical blocks in one vectorized GPU take, concat pinned local window.
    const row_base_blk = try sc.mul(try sc.reshape(try sc.arange(0, @floatFromInt(bh), 1, .int32), &.{ bh, 1 }), try sc.fromSlice(i32, &.{num_hist_blocks}, &.{1}));
    const flat_blk_ids = try sc.reshape(try sc.add(top_sorted, row_base_blk), &.{bh * k_keep});
    const k_blks = try sc.reshape(k_hist, &.{ bh * num_hist_blocks, bs, d });
    const v_blks = try sc.reshape(v_hist, &.{ bh * num_hist_blocks, bs, d_v });
    const k_sel_hist = try sc.reshape(try sc.take(k_blks, flat_blk_ids, 0), &.{ b, h_kv, k_keep * bs, d });
    const v_sel_hist = try sc.reshape(try sc.take(v_blks, flat_blk_ids, 0), &.{ b, h_kv, k_keep * bs, d_v });

    const k_final = try sc.concat(&.{ k_sel_hist, k_local }, 2);
    const v_final = try sc.concat(&.{ v_sel_hist, v_local }, 2);

    // 7. Exact SDPA over the compact selected KV subset (`<= budget_tokens`).
    return g.keep(try sc.sdpa(q, k_final, v_final, scale, sdpa_mask));
}

// ── Tests ──

const testing = std.testing;
const mlx = @import("../../../mlx/ffi.zig");
const parity = @import("../../testing/parity.zig");

fn fillDeterministic(rnd: std.Random, out: []f32) void {
    for (out) |*x| {
        x.* = @as(f32, @floatFromInt(rnd.intRangeAtMost(i32, -32, 32))) / 32.0;
    }
}

fn readF32Host(g: *ops.Graph, x: ops.Array) ![]const f32 {
    const f = try g.contiguous(if (ops.dtype(x) == .float32) x else try g.astype(x, .float32));
    return parity.hostF32(f);
}

fn refSoftmaxPool(
    out: []f64,
    k_idx: []const f32,
    q_hat: []const f32,
    b: usize,
    seq_len: usize,
    d_i: usize,
    pool_stride: usize,
) void {
    const groups = seq_len / pool_stride;
    const inv_sqrt_d: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(d_i)));
    for (0..b) |bi| {
        for (0..groups) |gi| {
            var max_l: f64 = -std.math.inf(f64);
            var logits: [64]f64 = undefined;
            std.debug.assert(pool_stride <= logits.len);
            for (0..pool_stride) |j| {
                const tok = gi * pool_stride + j;
                const base = (bi * seq_len + tok) * d_i;
                var dot: f64 = 0;
                for (0..d_i) |d| dot += @as(f64, q_hat[d]) * @as(f64, k_idx[base + d]);
                logits[j] = dot * inv_sqrt_d;
                max_l = @max(max_l, logits[j]);
            }
            var sum_w: f64 = 0;
            var w: [64]f64 = undefined;
            for (0..pool_stride) |j| {
                w[j] = @exp(logits[j] - max_l);
                sum_w += w[j];
            }
            const out_base = (bi * groups + gi) * d_i;
            @memset(out[out_base .. out_base + d_i], 0);
            for (0..pool_stride) |j| {
                const w_norm = w[j] / sum_w;
                const tok = gi * pool_stride + j;
                const in_base = (bi * seq_len + tok) * d_i;
                for (0..d_i) |d| out[out_base + d] += w_norm * @as(f64, k_idx[in_base + d]);
            }
        }
    }
}

fn refIndexScoreAndTopK(
    out_scores: []f64,
    out_blocks: []i32,
    cfg: Msa2Config,
    q_idx: []const f32,
    pooled_k: []const f32,
    b: usize,
    s_q: usize,
    g_len: usize,
    q_start_pos: u32,
) void {
    const h_i: usize = cfg.index_heads;
    const d_i: usize = cfg.index_head_dim;
    const p: usize = cfg.pooledKeysPerBlock();
    const num_blocks: usize = (g_len + p - 1) / p;
    const max_pos: u32 = q_start_pos + @as(u32, @intCast(s_q)) - 1;
    const max_visible: usize = @min(num_blocks, @as(usize, max_pos / cfg.block_size + 1));
    const k_eff: usize = @min(@as(usize, cfg.top_k_blocks), max_visible);
    const inv_sqrt_d: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(d_i)));

    for (0..b) |bi| {
        for (0..s_q) |r| {
            const pos: u32 = q_start_pos + @as(u32, @intCast(r));
            const local_b: usize = pos / cfg.block_size;
            const row_score_base = (bi * s_q + r) * num_blocks;

            for (0..num_blocks) |blk| {
                if (@as(u64, blk) * cfg.block_size > pos) {
                    out_scores[row_score_base + blk] = -std.math.inf(f64);
                    continue;
                }
                var best: f64 = -std.math.inf(f64);
                for (0..h_i) |hi| {
                    const q_base = ((bi * h_i + hi) * s_q + r) * d_i;
                    var j: usize = blk * p;
                    const j_end: usize = @min((blk + 1) * p, g_len);
                    while (j < j_end) : (j += 1) {
                        const k_base = (bi * g_len + j) * d_i;
                        var dot: f64 = 0;
                        for (0..d_i) |d| dot += @as(f64, q_idx[q_base + d]) * @as(f64, pooled_k[k_base + d]);
                        best = @max(best, dot * inv_sqrt_d);
                    }
                }
                out_scores[row_score_base + blk] = best;
            }

            // Greedy exact selection matching forced-pin + descending score + lower-index tie-break.
            const row_blk_base = (bi * s_q + r) * k_eff;
            var chosen: [256]bool = @splat(false);
            std.debug.assert(num_blocks <= chosen.len);
            var n_valid: usize = 0;
            for (0..k_eff) |_| {
                var best_blk: ?usize = null;
                var best_forced = false;
                var best_val: f64 = -std.math.inf(f64);
                for (0..num_blocks) |blk| {
                    if (chosen[blk]) continue;
                    if (@as(u64, blk) * cfg.block_size > pos) continue;
                    const forced = (blk < cfg.sink_blocks) or (blk == local_b);
                    const val = out_scores[row_score_base + blk];
                    const better = if (best_blk == null)
                        true
                    else if (forced != best_forced)
                        forced
                    else if (forced)
                        false // both forced: lower index already seen first
                    else
                        val > best_val;
                    if (better) {
                        best_blk = blk;
                        best_forced = forced;
                        best_val = val;
                    }
                }
                if (best_blk) |bb| {
                    chosen[bb] = true;
                    out_blocks[row_blk_base + n_valid] = @intCast(bb);
                    n_valid += 1;
                }
            }
            std.mem.sort(i32, out_blocks[row_blk_base .. row_blk_base + n_valid], {}, std.sort.asc(i32));
            for (n_valid..k_eff) |slot| out_blocks[row_blk_base + slot] = INVALID_BLOCK_ID;
        }
    }
}

fn refSharedKvSparseAttention(
    out: []f64,
    cfg: Msa2Config,
    q: []const f32,
    kv_shared: []const f32,
    selected_blocks: []const i32,
    b: usize,
    s_q: usize,
    l_kv: usize,
    k_eff: usize,
    q_start_pos: u32,
    scale: f64,
) void {
    const h_q: usize = cfg.num_heads;
    const h_kv: usize = cfg.num_kv_heads;
    const gqa: usize = cfg.gqaRatio();
    const d_h: usize = cfg.head_dim;
    const rope_dim: usize = cfg.rope_dim;
    const d_v: usize = cfg.valueDim();
    const bs: usize = cfg.block_size;

    for (0..b) |bi| {
        for (0..h_q) |hq| {
            const hkv = hq / gqa;
            for (0..s_q) |r| {
                const pos: usize = @as(usize, q_start_pos) + r;
                const q_base = ((bi * h_q + hq) * s_q + r) * d_h;
                const blk_base = (bi * s_q + r) * k_eff;
                const out_base = ((bi * h_q + hq) * s_q + r) * d_v;

                var m: f64 = -std.math.inf(f64);
                var z: f64 = 0;
                @memset(out[out_base .. out_base + d_v], 0);

                for (0..k_eff) |ki| {
                    const blk_id = selected_blocks[blk_base + ki];
                    if (blk_id < 0) continue;
                    const blk_u: usize = @intCast(blk_id);
                    for (0..bs) |off| {
                        const tok = blk_u * bs + off;
                        if (tok >= l_kv or tok > pos) continue;
                        const kv_base = ((bi * h_kv + hkv) * l_kv + tok) * d_h;
                        var dot: f64 = 0;
                        for (0..d_h) |d| dot += @as(f64, q[q_base + d]) * @as(f64, kv_shared[kv_base + d]);
                        const s = dot * scale;
                        const m_new = @max(m, s);
                        const f = @exp(m - m_new);
                        const w = @exp(s - m_new);
                        z = z * f + w;
                        for (0..d_v) |d| {
                            out[out_base + d] = out[out_base + d] * f + w * @as(f64, kv_shared[kv_base + rope_dim + d]);
                        }
                        m = m_new;
                    }
                }
                for (0..d_v) |d| out[out_base + d] /= z;
            }
        }
    }
}

test "Msa2Config: 4 KiB FP8 page geometry, rotary-free value dim, compression ratio, validation" {
    const cfg = Msa2Config{};
    try cfg.validate();
    try testing.expectEqual(@as(u32, 128), cfg.num_heads);
    try testing.expectEqual(@as(u32, 1), cfg.num_kv_heads);
    try testing.expectEqual(@as(u32, 256), cfg.head_dim);
    try testing.expectEqual(@as(u32, 64), cfg.rope_dim);
    try testing.expectEqual(@as(u32, 192), cfg.valueDim());
    try testing.expectEqual(@as(u32, 192), cfg.value_dim());
    try testing.expectEqual(@as(u32, 16), cfg.index_heads);
    try testing.expectEqual(@as(u32, 128), cfg.index_head_dim);
    try testing.expectEqual(@as(u32, 16), cfg.block_size);
    try testing.expectEqual(@as(u32, 4), cfg.pool_stride);
    try testing.expectEqual(@as(u32, 4), cfg.pooledKeysPerBlock());
    try testing.expectEqual(@as(u32, 128), cfg.top_k_blocks);
    try testing.expectEqual(@as(u32, 1), cfg.sink_blocks);
    try testing.expectEqual(@as(u32, 2), cfg.lookahead_layers);

    // Exact 1 MFlashKV 4 KiB SSD page: 16 * 256 == 4096 bytes.
    try testing.expectEqual(@as(u32, 4096), cfg.fp8BlockBytes());
    try testing.expectEqual(@as(u32, 4096), fp8BlockBytes(cfg));
    try testing.expectEqual(@as(f32, 4.0), cfg.kvCompressionRatioVsMsa());

    // Invalid geometries rejected cleanly.
    try testing.expectError(error.InvalidMsa2Config, (Msa2Config{ .rope_dim = 256 }).validate());
    try testing.expectError(error.InvalidMsa2Config, (Msa2Config{ .block_size = 15, .pool_stride = 4 }).validate());
    try testing.expectError(error.InvalidMsa2Config, (Msa2Config{ .top_k_blocks = 1, .sink_blocks = 1 }).validate());
    try testing.expectError(error.InvalidMsa2Config, (Msa2Config{ .num_heads = 10, .num_kv_heads = 3 }).validate());
}

test "softmaxPoolCompress: exact FP32 reference parity and Msa2IndexCache batch-vs-incremental equivalence" {
    const a = testing.allocator;
    const s = mlx.gpuStream();
    const before = ops.liveForTest();

    const cfg: Msa2Config = .{
        .num_heads = 8,
        .num_kv_heads = 1,
        .head_dim = 32,
        .rope_dim = 8,
        .index_heads = 4,
        .index_head_dim = 16,
        .block_size = 16,
        .pool_stride = 4,
        .top_k_blocks = 4,
        .sink_blocks = 1,
        .lookahead_layers = 2,
    };

    const b: usize = 2;
    const seq_len: usize = 20; // 5 full windows of 4
    const d_i: usize = cfg.index_head_dim;

    var prng = std.Random.DefaultPrng.init(0x4D53_4132);
    const rnd = prng.random();
    const k_host = try a.alloc(f32, b * seq_len * d_i);
    defer a.free(k_host);
    const q_host = try a.alloc(f32, d_i);
    defer a.free(q_host);
    fillDeterministic(rnd, k_host);
    fillDeterministic(rnd, q_host);

    const ref_out = try a.alloc(f64, b * (seq_len / cfg.pool_stride) * d_i);
    defer a.free(ref_out);
    refSoftmaxPool(ref_out, k_host, q_host, b, seq_len, d_i, cfg.pool_stride);

    {
        var g = ops.Graph.init(a, s);
        defer g.deinit();

        const k_arr = try g.fromSlice(f32, k_host, &.{ @intCast(b), @intCast(seq_len), @intCast(d_i) });
        const q_arr = try g.fromSlice(f32, q_host, &.{@intCast(d_i)});

        const batch_pooled = try softmaxPoolCompress(&g, k_arr, q_arr, cfg.pool_stride);
        try testing.expectEqualSlices(c_int, &.{ @intCast(b), @intCast(seq_len / cfg.pool_stride), @intCast(d_i) }, ops.shape(batch_pooled));

        const got_batch = try readF32Host(&g, batch_pooled);
        for (ref_out, got_batch) |w, got| {
            try testing.expectApproxEqAbs(w, @as(f64, got), 1e-5);
        }

        // Non-divisible length fails loudly.
        const bad_k = try g.sliceAxis(k_arr, 1, 0, 5);
        try testing.expectError(error.LengthNotDivisibleByPoolStride, softmaxPoolCompress(&g, bad_k, q_arr, cfg.pool_stride));

        // Incremental token-by-token and irregular-chunk append into Msa2IndexCache must match batch exactly.
        var cache_tok = try Msa2IndexCache.init(a, s, cfg);
        defer cache_tok.deinit();
        for (0..seq_len) |t| {
            const step_k = try g.sliceAxis(k_arr, 1, @intCast(t), @intCast(t + 1));
            try cache_tok.append(step_k, q_arr);
            try testing.expectEqual(t + 1, cache_tok.totalTokens());
            try testing.expectEqual((t + 1) / cfg.pool_stride, cache_tok.numPooled());
            try testing.expectEqual((t + 1) % cfg.pool_stride, cache_tok.tailLen());
        }
        try testing.expect(cache_tok.tailKeys() == null);
        const inc_pooled = cache_tok.pooledKeys().?;
        const got_inc = try readF32Host(&g, inc_pooled);
        for (got_batch, got_inc) |gb, gi| {
            try testing.expectApproxEqAbs(gb, gi, 1e-6);
        }

        // Irregular chunks ending with a non-empty tail (total 19 tokens = 4 pooled + 3 tail).
        var cache_irr = try Msa2IndexCache.init(a, s, cfg);
        defer cache_irr.deinit();
        const chunks = [_]usize{ 1, 2, 1, 3, 5, 4, 3 }; // sums to 19
        var offset: usize = 0;
        for (chunks) |len| {
            const sl = try g.sliceAxis(k_arr, 1, @intCast(offset), @intCast(offset + len));
            try cache_irr.append(sl, q_arr);
            offset += len;
        }
        try testing.expectEqual(@as(usize, 19), cache_irr.totalTokens());
        try testing.expectEqual(@as(usize, 4), cache_irr.numPooled());
        try testing.expectEqual(@as(usize, 3), cache_irr.tailLen());

        const flushed = (try cache_irr.pooledKeysWithFlushedTail(&g, q_arr)).?;
        try testing.expectEqualSlices(c_int, &.{ @intCast(b), 5, @intCast(d_i) }, ops.shape(flushed));
        // First 4 pooled keys match batch prefix [0..4], 5th matches 3-token partial tail softmax.
        const flushed_host = try readF32Host(&g, flushed);
        for (0..b) |bi| {
            for (0..4) |gi| {
                for (0..d_i) |d| {
                    const f_idx = (bi * 5 + gi) * d_i + d;
                    const b_idx = (bi * 5 + gi) * d_i + d;
                    try testing.expectApproxEqAbs(got_batch[b_idx], flushed_host[f_idx], 1e-6);
                }
            }
        }
        // Check 5th pooled key against partial 3-token softmax reference on tokens 16..19.
        const tail_k_host = try a.alloc(f32, b * 3 * d_i);
        defer a.free(tail_k_host);
        for (0..b) |bi| {
            const src_base = (bi * seq_len + 16) * d_i;
            @memcpy(tail_k_host[bi * 3 * d_i ..][0 .. 3 * d_i], k_host[src_base .. src_base + 3 * d_i]);
        }
        const tail_ref = try a.alloc(f64, b * d_i);
        defer a.free(tail_ref);
        refSoftmaxPool(tail_ref, tail_k_host, q_host, b, 3, d_i, 3);
        for (0..b) |bi| {
            for (0..d_i) |d| {
                try testing.expectApproxEqAbs(tail_ref[bi * d_i + d], @as(f64, flushed_host[(bi * 5 + 4) * d_i + d]), 1e-5);
            }
        }
    }

    try testing.expectEqual(before, ops.liveForTest());
}

test "indexScoreAndTopK: exp-free Max-Max parity, causal mask, sink+local pinning, tie determinism" {
    const a = testing.allocator;
    const s = mlx.gpuStream();
    const before = ops.liveForTest();

    const cfg: Msa2Config = .{
        .num_heads = 8,
        .num_kv_heads = 1,
        .head_dim = 32,
        .rope_dim = 8,
        .index_heads = 4,
        .index_head_dim = 16,
        .block_size = 8,
        .pool_stride = 2, // P = 4 pooled keys per block
        .top_k_blocks = 4,
        .sink_blocks = 1,
        .lookahead_layers = 2,
    };

    var prng = std.Random.DefaultPrng.init(0x709B_10C4);
    const rnd = prng.random();

    // Case 1: Random multi-batch prefill with partial last block (G = 26 -> 7 blocks, last block has 2 keys).
    // q_start_pos = 4, S_q = 28 spans blocks 0..3 so early rows have fewer visible blocks than k_eff = 4.
    {
        const b: usize = 2;
        const h_i: usize = cfg.index_heads;
        const s_q: usize = 28;
        const d_i: usize = cfg.index_head_dim;
        const g_len: usize = 26;
        const num_blocks: usize = (g_len + cfg.pooledKeysPerBlock() - 1) / cfg.pooledKeysPerBlock();
        const q_start_pos: u32 = 4;

        const q_host = try a.alloc(f32, b * h_i * s_q * d_i);
        defer a.free(q_host);
        const pk_host = try a.alloc(f32, b * g_len * d_i);
        defer a.free(pk_host);
        fillDeterministic(rnd, q_host);
        fillDeterministic(rnd, pk_host);

        const want_scores = try a.alloc(f64, b * s_q * num_blocks);
        defer a.free(want_scores);
        const k_eff: usize = 4;
        const want_blocks = try a.alloc(i32, b * s_q * k_eff);
        defer a.free(want_blocks);
        refIndexScoreAndTopK(want_scores, want_blocks, cfg, q_host, pk_host, b, s_q, g_len, q_start_pos);

        var g = ops.Graph.init(a, s);
        defer g.deinit();
        const q_arr = try g.fromSlice(f32, q_host, &.{ @intCast(b), @intCast(h_i), @intCast(s_q), @intCast(d_i) });
        const pk_arr = try g.fromSlice(f32, pk_host, &.{ @intCast(b), @intCast(g_len), @intCast(d_i) });

        const res = try indexScoreAndTopK(&g, cfg, q_arr, pk_arr, q_start_pos);
        try testing.expectEqual(@as(u32, @intCast(num_blocks)), res.num_blocks);
        try testing.expectEqual(@as(u32, @intCast(k_eff)), res.k_eff);

        const got_scores = try readF32Host(&g, res.block_scores);
        const got_blocks_f = try readF32Host(&g, res.selected_blocks);

        for (want_scores, got_scores) |w, got| {
            if (std.math.isNegativeInf(w)) {
                try testing.expect(std.math.isNegativeInf(got));
            } else {
                try testing.expectApproxEqAbs(w, @as(f64, got), 1e-5);
            }
        }
        for (want_blocks, got_blocks_f) |wb, gbf| {
            try testing.expectEqual(wb, @as(i32, @intFromFloat(gbf)));
        }
    }

    // Case 2: Explicit sink + local pinning when sink & local have strictly lowest scores,
    // plus exact tie-breaking (identical pooled keys -> lower block IDs strictly win).
    {
        const b: usize = 1;
        const h_i: usize = cfg.index_heads;
        const s_q: usize = 1;
        const d_i: usize = cfg.index_head_dim;
        const num_blocks: usize = 8;
        const g_len: usize = num_blocks * cfg.pooledKeysPerBlock();
        const q_pos: u32 = 58; // local_b = 58 / 8 = 7

        const q_host = try a.alloc(f32, b * h_i * s_q * d_i);
        defer a.free(q_host);
        @memset(q_host, 0);
        for (0..h_i) |hi| q_host[hi * d_i] = 1.0;

        const pk_host = try a.alloc(f32, b * g_len * d_i);
        defer a.free(pk_host);
        @memset(pk_host, 0);
        // Set block scores via dim 0:
        // Block 0 (sink): -50.0, Block 7 (local): -60.0 -> BOTH must still be selected!
        // Blocks 1, 2, 3, 4, 5, 6: tie at +5.0 -> lower indices 1 and 2 must win the remaining 2 slots!
        const blk_vals = [8]f32{ -50.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, -60.0 };
        for (0..num_blocks) |blk| {
            for (0..cfg.pooledKeysPerBlock()) |j| {
                pk_host[(blk * cfg.pooledKeysPerBlock() + j) * d_i] = blk_vals[blk];
            }
        }

        var g = ops.Graph.init(a, s);
        defer g.deinit();
        const q_arr = try g.fromSlice(f32, q_host, &.{ 1, @intCast(h_i), 1, @intCast(d_i) });
        const pk_arr = try g.fromSlice(f32, pk_host, &.{ 1, @intCast(g_len), @intCast(d_i) });

        const res = try indexScoreAndTopK(&g, cfg, q_arr, pk_arr, q_pos);
        const got_blocks_f = try readF32Host(&g, res.selected_blocks);
        const expected = [_]i32{ 0, 1, 2, 7 };
        try testing.expectEqual(expected.len, got_blocks_f.len);
        for (expected, got_blocks_f) |want, got_f| {
            try testing.expectEqual(want, @as(i32, @intFromFloat(got_f)));
        }
    }

    try testing.expectEqual(before, ops.liveForTest());
}

test "sharedKvSparseAttention: exact FP64 parity for prefill (S_q=8) and decode (S_q=1), rotary-free V" {
    const a = testing.allocator;
    const s = mlx.gpuStream();
    const before = ops.liveForTest();

    const cfg: Msa2Config = .{
        .num_heads = 8,
        .num_kv_heads = 1,
        .head_dim = 32,
        .rope_dim = 8, // d_v = 24
        .index_heads = 4,
        .index_head_dim = 16,
        .block_size = 8,
        .pool_stride = 2,
        .top_k_blocks = 3,
        .sink_blocks = 1,
        .lookahead_layers = 2,
    };

    var prng = std.Random.DefaultPrng.init(0x5A2A_77E1);
    const rnd = prng.random();
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim)));

    // Case 1: Prefill (S_q = 8, B = 2, partial last block L_kv = 37, q_start_pos = 29,
    // includes a row with an INVALID_BLOCK_ID sentinel to verify sentinel masking).
    {
        const b: usize = 2;
        const h_q: usize = cfg.num_heads;
        const s_q: usize = 8;
        const l_kv: usize = 37; // 4 full blocks (0..3) + partial block 4 (tokens 32..36)
        const d_h: usize = cfg.head_dim;
        const d_v: usize = cfg.valueDim();
        const k_eff: usize = cfg.top_k_blocks;
        const q_start_pos: u32 = 29; // covers positions 29..36 (local blocks 3 and 4)

        const q_host = try a.alloc(f32, b * h_q * s_q * d_h);
        defer a.free(q_host);
        const kv_host = try a.alloc(f32, b * 1 * l_kv * d_h);
        defer a.free(kv_host);
        fillDeterministic(rnd, q_host);
        fillDeterministic(rnd, kv_host);

        const sel_host = try a.alloc(i32, b * s_q * k_eff);
        defer a.free(sel_host);
        for (0..b) |bi| {
            for (0..s_q) |r| {
                const pos: u32 = q_start_pos + @as(u32, @intCast(r));
                const local_b: i32 = @intCast(pos / cfg.block_size);
                const row_base = (bi * s_q + r) * k_eff;
                if (r == 0 and bi == 1) {
                    // Exercise sentinel handling alongside valid blocks.
                    sel_host[row_base + 0] = 0;
                    sel_host[row_base + 1] = local_b;
                    sel_host[row_base + 2] = INVALID_BLOCK_ID;
                } else {
                    sel_host[row_base + 0] = 0;
                    sel_host[row_base + 1] = @intCast((bi + r) % 2 + 1); // block 1 or 2
                    sel_host[row_base + 2] = local_b;
                }
            }
        }

        const want = try a.alloc(f64, b * h_q * s_q * d_v);
        defer a.free(want);
        refSharedKvSparseAttention(want, cfg, q_host, kv_host, sel_host, b, s_q, l_kv, k_eff, q_start_pos, scale);

        var g = ops.Graph.init(a, s);
        defer g.deinit();
        const q_arr = try g.fromSlice(f32, q_host, &.{ @intCast(b), @intCast(h_q), @intCast(s_q), @intCast(d_h) });
        const kv_arr = try g.fromSlice(f32, kv_host, &.{ @intCast(b), 1, @intCast(l_kv), @intCast(d_h) });
        const sel_arr = try g.fromSlice(i32, sel_host, &.{ @intCast(b), @intCast(s_q), @intCast(k_eff) });

        const out = try sharedKvSparseAttention(&g, cfg, q_arr, kv_arr, sel_arr, q_start_pos, scale);
        try testing.expectEqualSlices(c_int, &.{ @intCast(b), @intCast(h_q), @intCast(s_q), @intCast(d_v) }, ops.shape(out));

        const got = try readF32Host(&g, out);
        for (want, got) |w, gv| {
            try testing.expectApproxEqAbs(w, @as(f64, gv), 5e-4);
        }
    }

    // Case 2: Decode (S_q = 1) for both B = 1 fast path and B = 2 batched path,
    // verifying rotary-free value output width d_v = d_h - d_R AND decode == prefill parity.
    for ([_]usize{ 1, 2 }) |b| {
        const h_q: usize = cfg.num_heads;
        const l_kv: usize = 43; // partial last block 5 (tokens 40..42)
        const d_h: usize = cfg.head_dim;
        const d_v: usize = cfg.valueDim();
        const k_eff: usize = cfg.top_k_blocks;
        const q_pos: u32 = 41; // mid-way through block 5 (token 42 must be causally masked!)

        const q_host = try a.alloc(f32, b * h_q * 1 * d_h);
        defer a.free(q_host);
        const kv_host = try a.alloc(f32, b * 1 * l_kv * d_h);
        defer a.free(kv_host);
        fillDeterministic(rnd, q_host);
        fillDeterministic(rnd, kv_host);

        const sel_host = try a.alloc(i32, b * 1 * k_eff);
        defer a.free(sel_host);
        for (0..b) |bi| {
            sel_host[bi * k_eff + 0] = 0;
            sel_host[bi * k_eff + 1] = @intCast(2 + bi);
            sel_host[bi * k_eff + 2] = 5;
        }

        const want = try a.alloc(f64, b * h_q * 1 * d_v);
        defer a.free(want);
        refSharedKvSparseAttention(want, cfg, q_host, kv_host, sel_host, b, 1, l_kv, k_eff, q_pos, scale);

        var g = ops.Graph.init(a, s);
        defer g.deinit();
        const q_arr = try g.fromSlice(f32, q_host, &.{ @intCast(b), @intCast(h_q), 1, @intCast(d_h) });
        const kv_arr = try g.fromSlice(f32, kv_host, &.{ @intCast(b), 1, @intCast(l_kv), @intCast(d_h) });
        const sel_arr = try g.fromSlice(i32, sel_host, &.{ @intCast(b), 1, @intCast(k_eff) });

        const dec_out = try sharedKvSparseAttention(&g, cfg, q_arr, kv_arr, sel_arr, q_pos, scale);
        const pre_out = try sharedKvSparsePrefill(&g, cfg, q_arr, kv_arr, sel_arr, q_pos, scale);
        try testing.expectEqualSlices(c_int, &.{ @intCast(b), @intCast(h_q), 1, @intCast(d_v) }, ops.shape(dec_out));

        const got_dec = try readF32Host(&g, dec_out);
        const got_pre = try readF32Host(&g, pre_out);
        for (want, got_dec, got_pre) |w, gd, gp| {
            try testing.expectApproxEqAbs(w, @as(f64, gd), 5e-4);
            try testing.expectApproxEqAbs(gd, gp, 1e-4);
        }
    }

    // Case 3: End-to-end incremental pipeline (Msa2IndexCache -> indexScoreAndTopK -> sharedKvSparseAttention).
    {
        var g = ops.Graph.init(a, s);
        defer g.deinit();

        const l_kv: usize = 32; // 4 blocks of 8
        const q_idx_h = try a.alloc(f32, cfg.index_heads * cfg.index_head_dim);
        defer a.free(q_idx_h);
        const k_idx_h = try a.alloc(f32, l_kv * cfg.index_head_dim);
        defer a.free(k_idx_h);
        const q_hat_h = try a.alloc(f32, cfg.index_head_dim);
        defer a.free(q_hat_h);
        const q_attn_h = try a.alloc(f32, cfg.num_heads * cfg.head_dim);
        defer a.free(q_attn_h);
        const kv_h = try a.alloc(f32, l_kv * cfg.head_dim);
        defer a.free(kv_h);
        for ([_][]f32{ q_idx_h, k_idx_h, q_hat_h, q_attn_h, kv_h }) |buf| fillDeterministic(rnd, buf);

        const q_hat = try g.fromSlice(f32, q_hat_h, &.{@intCast(cfg.index_head_dim)});
        const k_idx_all = try g.fromSlice(f32, k_idx_h, &.{ 1, @intCast(l_kv), @intCast(cfg.index_head_dim) });

        var cache = try Msa2IndexCache.init(a, s, cfg);
        defer cache.deinit();
        try cache.append(k_idx_all, q_hat);

        const q_idx = try g.fromSlice(f32, q_idx_h, &.{ 1, @intCast(cfg.index_heads), 1, @intCast(cfg.index_head_dim) });
        const topk = try indexScoreAndTopK(&g, cfg, q_idx, cache.pooledKeys().?, @intCast(l_kv - 1));
        const q_attn = try g.fromSlice(f32, q_attn_h, &.{ 1, @intCast(cfg.num_heads), 1, @intCast(cfg.head_dim) });
        const kv_arr = try g.fromSlice(f32, kv_h, &.{ 1, 1, @intCast(l_kv), @intCast(cfg.head_dim) });
        const out = try sharedKvSparseAttention(&g, cfg, q_attn, kv_arr, topk.selected_blocks, @intCast(l_kv - 1), null);
        try testing.expectEqualSlices(c_int, &.{ 1, @intCast(cfg.num_heads), 1, @intCast(cfg.valueDim()) }, ops.shape(out));

        // Verify output matches FP64 reference over the selected blocks.
        const sel_f = try readF32Host(&g, topk.selected_blocks);
        var sel_i: [3]i32 = undefined;
        for (sel_f, &sel_i) |sf, *si| si.* = @intFromFloat(sf);
        const want = try a.alloc(f64, cfg.num_heads * cfg.valueDim());
        defer a.free(want);
        refSharedKvSparseAttention(want, cfg, q_attn_h, kv_h, &sel_i, 1, 1, l_kv, 3, @intCast(l_kv - 1), scale);
        const got = try readF32Host(&g, out);
        for (want, got) |w, gv| try testing.expectApproxEqAbs(w, @as(f64, gv), 5e-4);

        // Verify bf16 input preserves bf16 output dtype cleanly.
        const q_bf16 = try g.astype(q_attn, .bfloat16);
        const kv_bf16 = try g.astype(kv_arr, .bfloat16);
        const out_bf16 = try sharedKvSparseAttention(&g, cfg, q_bf16, kv_bf16, topk.selected_blocks, @intCast(l_kv - 1), null);
        try testing.expectEqual(ops.Dtype.bfloat16, ops.dtype(out_bf16));
    }

    // Case 4: Chunked prefill (S_q = 40 > PREFILL_ROW_CHUNK = 32) matches FP64 reference.
    {
        const b: usize = 1;
        const h_q: usize = cfg.num_heads;
        const s_q: usize = 40;
        const l_kv: usize = 40;
        const d_h: usize = cfg.head_dim;
        const d_v: usize = cfg.valueDim();
        const k_eff: usize = cfg.top_k_blocks;

        const q_host = try a.alloc(f32, b * h_q * s_q * d_h);
        defer a.free(q_host);
        const kv_host = try a.alloc(f32, b * 1 * l_kv * d_h);
        defer a.free(kv_host);
        fillDeterministic(rnd, q_host);
        fillDeterministic(rnd, kv_host);

        const sel_host = try a.alloc(i32, b * s_q * k_eff);
        defer a.free(sel_host);
        for (0..s_q) |r| {
            const local_b: i32 = @intCast(r / cfg.block_size);
            sel_host[r * k_eff + 0] = 0;
            sel_host[r * k_eff + 1] = if (local_b > 1) local_b - 1 else INVALID_BLOCK_ID;
            sel_host[r * k_eff + 2] = if (local_b > 0) local_b else INVALID_BLOCK_ID;
        }

        const want = try a.alloc(f64, b * h_q * s_q * d_v);
        defer a.free(want);
        refSharedKvSparseAttention(want, cfg, q_host, kv_host, sel_host, b, s_q, l_kv, k_eff, 0, scale);

        var g = ops.Graph.init(a, s);
        defer g.deinit();
        const q_arr = try g.fromSlice(f32, q_host, &.{ 1, @intCast(h_q), @intCast(s_q), @intCast(d_h) });
        const kv_arr = try g.fromSlice(f32, kv_host, &.{ 1, 1, @intCast(l_kv), @intCast(d_h) });
        const sel_arr = try g.fromSlice(i32, sel_host, &.{ 1, @intCast(s_q), @intCast(k_eff) });

        const out = try sharedKvSparseAttention(&g, cfg, q_arr, kv_arr, sel_arr, 0, scale);
        try testing.expectEqualSlices(c_int, &.{ 1, @intCast(h_q), @intCast(s_q), @intCast(d_v) }, ops.shape(out));
        const got = try readF32Host(&g, out);
        for (want, got) |w, gv| try testing.expectApproxEqAbs(w, @as(f64, gv), 5e-4);
    }

    try testing.expectEqual(before, ops.liveForTest());
}

test "Msa2LookaheadSchedule: 2-layer offset routing across layers 0..5 with async prefetch window" {
    const a = testing.allocator;
    var sched = try Msa2LookaheadSchedule.init(a, 6, 2);
    defer sched.deinit();

    // Verify input source routing across layers 0..5.
    try testing.expectEqual(IndexerInputSource.own_layer_input, try sched.indexerSourceFor(0));
    try testing.expectEqual(IndexerInputSource.own_layer_input, try sched.indexerSourceFor(1));
    try testing.expectEqual(IndexerInputSource{ .pre_moe_residual = 0 }, try sched.indexerSourceFor(2));
    try testing.expectEqual(IndexerInputSource{ .pre_moe_residual = 1 }, try sched.indexerSourceFor(3));
    try testing.expectEqual(IndexerInputSource{ .pre_moe_residual = 2 }, try sched.indexerSourceFor(4));
    try testing.expectEqual(IndexerInputSource{ .pre_moe_residual = 3 }, try sched.indexerSourceFor(5));
    try testing.expectError(error.LayerOutOfRange, sched.indexerSourceFor(6));

    // Verify lookahead target mapping after each layer's attention.
    try testing.expectEqual(@as(?u32, 2), sched.lookaheadTargetAfterAttention(0));
    try testing.expectEqual(@as(?u32, 3), sched.lookaheadTargetAfterAttention(1));
    try testing.expectEqual(@as(?u32, 4), sched.lookaheadTargetAfterAttention(2));
    try testing.expectEqual(@as(?u32, 5), sched.lookaheadTargetAfterAttention(3));
    try testing.expectEqual(@as(?u32, null), sched.lookaheadTargetAfterAttention(4));
    try testing.expectEqual(@as(?u32, null), sched.lookaheadTargetAfterAttention(5));

    // Simulate full 6-layer forward step:
    //   Before layer l: submit async MFlashStore prefetch for `prefetchTargetBeforeLayer(l)`.
    //   At layer l attention: consume lookahead Top-K if l >= 2 (else inline).
    //   After layer l attention (pre-MoE residual x'_l): publish Top-K for target `l + 2`.
    const layer_blocks = [6][3]i32{
        .{ 0, 1, 2 },
        .{ 0, 2, 3 },
        .{ 0, 5, 7 }, // published from layer 0 -> consumed at layer 2
        .{ 0, 4, 8 }, // published from layer 1 -> consumed at layer 3
        .{ 0, 6, 9 }, // published from layer 2 -> consumed at layer 4
        .{ 0, 3, 10 }, // published from layer 3 -> consumed at layer 5
    };

    var prefetched: [6]bool = @splat(false);
    var consumed: [6]bool = @splat(false);

    for (0..6) |l_usize| {
        const l: u32 = @intCast(l_usize);

        // Before layer l runs: kick off MFlashStore async prefetch for target published at layer l - 1.
        if (sched.prefetchTargetBeforeLayer(l)) |pf_target| {
            try testing.expectEqual(l + 1, pf_target);
            const entry = sched.peekPublished(pf_target).?;
            try testing.expectEqual(RingSlotState.published, entry.state);
            try testing.expectEqualSlices(i32, &layer_blocks[pf_target], entry.host_block_ids);
            try sched.markPrefetchSubmitted(pf_target);
            prefetched[pf_target] = true;
        }

        // Layer l attention consumes precomputed Top-K for l >= 2.
        if (l < 2) {
            try testing.expect(!sched.hasReadyTopK(l));
            try testing.expectError(error.LayerUsesOwnInput, sched.consumeLookahead(l));
        } else {
            try testing.expect(sched.hasReadyTopK(l));
            var got = try sched.consumeLookahead(l);
            defer got.deinit(a);
            try testing.expectEqual(l, got.target_layer);
            try testing.expectEqual(l - 2, got.source_layer);
            try testing.expect(got.prefetch_submitted);
            try testing.expectEqualSlices(i32, &layer_blocks[l], got.host_block_ids);
            consumed[l] = true;
        }

        // Immediately after layer l attention (detached pre-MoE residual x'_l): publish target l + 2.
        if (sched.lookaheadTargetAfterAttention(l)) |target| {
            const pub_t = try sched.publishLookahead(l, null, &layer_blocks[target]);
            try testing.expectEqual(target, pub_t);
            // Duplicate publish into occupied slot fails loudly.
            try testing.expectError(error.RingSlotOccupied, sched.publishLookahead(l, null, &layer_blocks[target]));
        } else {
            try testing.expectError(error.NoLookaheadTarget, sched.publishLookahead(l, null, &.{}));
        }
    }

    try testing.expectEqual(@as(usize, 0), sched.activeCount());
    for (0..6) |l| {
        try testing.expectEqual(l >= 2, prefetched[l]);
        try testing.expectEqual(l >= 2, consumed[l]);
    }
}

test "msa2 gqaSparseAttention: exact parity when budget >= L_kv and >0.999 needle retrieval when sparse" {
    const a = testing.allocator;
    const stream = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(stream);
    const live_before = ops.liveForTest();
    {
        var g = ops.Graph.init(a, stream);
        defer g.deinit();

        var prng = std.Random.DefaultPrng.init(0x5A2_9911);
        const rnd = prng.random();

        // Case 1: budget >= L_kv -> exact parity with full dense SDPA (GQA H_q=8, H_kv=2, D=32, S_q=4).
        const b: usize = 1;
        const h_q: usize = 8;
        const h_kv: usize = 2;
        const s_q: usize = 4;
        const l_kv: usize = 64;
        const d: usize = 32;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));

        const q_buf = try a.alloc(f32, b * h_q * s_q * d);
        defer a.free(q_buf);
        const k_buf = try a.alloc(f32, b * h_kv * l_kv * d);
        defer a.free(k_buf);
        const v_buf = try a.alloc(f32, b * h_kv * l_kv * d);
        defer a.free(v_buf);
        fillDeterministic(rnd, q_buf);
        fillDeterministic(rnd, k_buf);
        fillDeterministic(rnd, v_buf);

        const q_arr = try g.fromSlice(f32, q_buf, &.{ b, h_q, s_q, d });
        const k_arr = try g.fromSlice(f32, k_buf, &.{ b, h_kv, l_kv, d });
        const v_arr = try g.fromSlice(f32, v_buf, &.{ b, h_kv, l_kv, d });

        const ref_full = try g.sdpa(q_arr, k_arr, v_arr, scale, .causal);
        const got_full = try gqaSparseAttention(&g, q_arr, k_arr, v_arr, scale, 128, 16, 4, 1, 2);
        const ref_f = try readF32Host(&g, ref_full);
        const got_f = try readF32Host(&g, got_full);
        for (ref_f, got_f) |r, x| try testing.expectApproxEqAbs(r, x, 1e-5);

        // Case 2: Sparse needle retrieval (L_kv=512, budget=128 = 4x compression, S_q=1 decode, bf16!).
        // Plant a strong needle token inside historical block 10 (token 165) matching query q.
        const l_long: usize = 512;
        const q_dec_buf = try a.alloc(f32, h_q * d);
        defer a.free(q_dec_buf);
        const k_long_buf = try a.alloc(f32, h_kv * l_long * d);
        defer a.free(k_long_buf);
        const v_long_buf = try a.alloc(f32, h_kv * l_long * d);
        defer a.free(v_long_buf);
        for (q_dec_buf) |*x| x.* = 0.0;
        for (0..h_q) |hi| {
            q_dec_buf[hi * d + 0] = 3.0;
            q_dec_buf[hi * d + 1] = 2.0;
        }
        // Small random background noise everywhere, high-norm needle at token 165 in block 10.
        fillDeterministic(rnd, k_long_buf);
        for (k_long_buf) |*x| x.* *= 0.05;
        fillDeterministic(rnd, v_long_buf);
        for (v_long_buf) |*x| x.* *= 0.05;
        for (0..h_kv) |ki| {
            const base = (ki * l_long + 165) * d;
            k_long_buf[base + 0] = 4.0;
            k_long_buf[base + 1] = 3.0;
            v_long_buf[base + 2] = 5.0;
            v_long_buf[base + 3] = -4.0;
        }

        const q_dec = try g.astype(try g.fromSlice(f32, q_dec_buf, &.{ 1, h_q, 1, d }), .bfloat16);
        const k_long = try g.astype(try g.fromSlice(f32, k_long_buf, &.{ 1, h_kv, l_long, d }), .bfloat16);
        const v_long = try g.astype(try g.fromSlice(f32, v_long_buf, &.{ 1, h_kv, l_long, d }), .bfloat16);

        const ref_sparse = try g.sdpa(q_dec, k_long, v_long, scale, .none);
        const got_sparse = try gqaSparseAttention(&g, q_dec, k_long, v_long, scale, 128, 16, 4, 1, 2);
        try testing.expectEqual(ops.Dtype.bfloat16, ops.dtype(got_sparse));

        const rs = try readF32Host(&g, ref_sparse);
        const gs = try readF32Host(&g, got_sparse);
        var dot: f64 = 0;
        var nr: f64 = 0;
        var ng: f64 = 0;
        for (rs, gs) |r, x| {
            dot += @as(f64, r) * @as(f64, x);
            nr += @as(f64, r) * @as(f64, r);
            ng += @as(f64, x) * @as(f64, x);
        }
        const cos = dot / (@sqrt(nr) * @sqrt(ng));
        try testing.expect(cos > 0.999);
    }
    try testing.expectEqual(live_before, ops.liveForTest());
}

test "msa2 gqaSparseAttentionWithCache: incremental bf16 k_bar cache matches cold pass across decode growth" {
    if (!parity.mlxDeviceUsable()) return;
    const live_before = ops.liveForTest();
    {
        var g = ops.Graph.init(testing.allocator, mlx.gpuStream());
        defer g.deinit();

        var rng = std.Random.DefaultPrng.init(0x5A2C_A5E1);
        const rnd = rng.random();
        const a = testing.allocator;
        const h_q: usize = 8;
        const h_kv: usize = 2;
        const d: usize = 32;
        const l_max: usize = 600;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));

        const q_buf = try a.alloc(f32, h_q * d);
        defer a.free(q_buf);
        const k_buf = try a.alloc(f32, h_kv * l_max * d);
        defer a.free(k_buf);
        const v_buf = try a.alloc(f32, h_kv * l_max * d);
        defer a.free(v_buf);
        fillDeterministic(rnd, q_buf);
        fillDeterministic(rnd, k_buf);
        fillDeterministic(rnd, v_buf);

        const q_arr = try g.astype(try g.fromSlice(f32, q_buf, &.{ 1, h_q, 1, d }), .bfloat16);
        const k_full = try g.astype(try g.fromSlice(f32, k_buf, &.{ 1, h_kv, l_max, d }), .bfloat16);
        const v_full = try g.astype(try g.fromSlice(f32, v_buf, &.{ 1, h_kv, l_max, d }), .bfloat16);

        var cached_bar = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cached_bar);
        var cached_toks: usize = 0;
        const slot: Msa2KeyIndexSlot = .{ .k_bar = &cached_bar, .pooled_tokens = &cached_toks };

        // Walk through 3 decode lengths: cold build (512), cache hit (515), incremental append (560).
        for ([_]c_int{ 512, 515, 560 }) |len| {
            const k_cur = try g.sliceAxis(k_full, 2, 0, len);
            const v_cur = try g.sliceAxis(v_full, 2, 0, len);
            const cold = try gqaSparseAttention(&g, q_arr, k_cur, v_cur, scale, 128, 16, 4, 1, 2);
            const hot = try gqaSparseAttentionWithCache(&g, q_arr, k_cur, v_cur, scale, 128, 16, 4, 1, 2, slot);
            const cold_f = try readF32Host(&g, cold);
            const hot_f = try readF32Host(&g, hot);
            for (cold_f, hot_f) |c_val, h_val| try testing.expectApproxEqAbs(c_val, h_val, 1e-5);
        }
        try testing.expectEqual(@as(usize, 560), cached_toks);
    }
    try testing.expectEqual(live_before, ops.liveForTest());
}

test "msa2 gqaSparseAttentionWithCache: fused zero-copy Metal decode path (hd=256 bf16, Qwen4/Qwen3.8)" {
    if (!parity.mlxDeviceUsable()) return;
    const live_before = ops.liveForTest();
    {
        var g = ops.Graph.init(testing.allocator, mlx.gpuStream());
        defer g.deinit();

        var rng = std.Random.DefaultPrng.init(0x5A2F_0256);
        const rnd = rng.random();
        const a = testing.allocator;
        const h_q: usize = 16;
        const h_kv: usize = 2;
        const d: usize = 256;
        const l_max: usize = 600;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));

        const q_buf = try a.alloc(f32, h_q * d);
        defer a.free(q_buf);
        const k_buf = try a.alloc(f32, h_kv * l_max * d);
        defer a.free(k_buf);
        const v_buf = try a.alloc(f32, h_kv * l_max * d);
        defer a.free(v_buf);
        @memset(q_buf, 0.0);
        for (0..h_q) |hi| {
            q_buf[hi * d + 0] = 10.0;
            q_buf[hi * d + 1] = 8.0;
        }
        fillDeterministic(rnd, k_buf);
        for (k_buf) |*x| x.* *= 0.04;
        fillDeterministic(rnd, v_buf);
        for (v_buf) |*x| x.* *= 0.04;
        // Plant needle inside block 10 (token 165): dot*scale = 164/16 = 10.25 -> exp(10.25) >> 511 background.
        for (0..h_kv) |ki| {
            const base = (ki * l_max + 165) * d;
            k_buf[base + 0] = 10.0;
            k_buf[base + 1] = 8.0;
            v_buf[base + 2] = 6.0;
            v_buf[base + 3] = -5.0;
        }

        const q_arr = try g.astype(try g.fromSlice(f32, q_buf, &.{ 1, h_q, 1, d }), .bfloat16);
        const k_full = try g.astype(try g.fromSlice(f32, k_buf, &.{ 1, h_kv, l_max, d }), .bfloat16);
        const v_full = try g.astype(try g.fromSlice(f32, v_buf, &.{ 1, h_kv, l_max, d }), .bfloat16);

        var cached_bar = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cached_bar);
        var cached_toks: usize = 0;
        const slot: Msa2KeyIndexSlot = .{ .k_bar = &cached_bar, .pooled_tokens = &cached_toks };

        // Exercise cold build (512), non-multiple-of-16 incomplete tail (515), and incremental grow (560).
        // Budget 256 -> kb=16 >= 8 -> triggers fused Metal qsaSelectTopBlocks + sparse_block.decode.attend!
        for ([_]c_int{ 512, 515, 560 }) |len| {
            const k_cur = try g.sliceAxis(k_full, 2, 0, len);
            const v_cur = try g.sliceAxis(v_full, 2, 0, len);
            const ref = try g.sdpa(q_arr, k_cur, v_cur, scale, .none);
            const cold = try gqaSparseAttention(&g, q_arr, k_cur, v_cur, scale, 256, 16, 4, 2, 4);
            const hot = try gqaSparseAttentionWithCache(&g, q_arr, k_cur, v_cur, scale, 256, 16, 4, 2, 4, slot);
            try testing.expectEqual(ops.Dtype.bfloat16, ops.dtype(hot));

            const ref_f = try readF32Host(&g, ref);
            const cold_f = try readF32Host(&g, cold);
            const hot_f = try readF32Host(&g, hot);
            for (cold_f, hot_f) |c_val, h_val| try testing.expectApproxEqAbs(c_val, h_val, 1e-5);
            var dot: f64 = 0;
            var nr: f64 = 0;
            var nh: f64 = 0;
            for (ref_f, hot_f) |r, h| {
                dot += @as(f64, r) * @as(f64, h);
                nr += @as(f64, r) * @as(f64, r);
                nh += @as(f64, h) * @as(f64, h);
            }
            try testing.expect(dot / (@sqrt(nr) * @sqrt(nh)) > 0.999);
        }
        try testing.expectEqual(@as(usize, 560), cached_toks);
    }
    try testing.expectEqual(live_before, ops.liveForTest());
}
