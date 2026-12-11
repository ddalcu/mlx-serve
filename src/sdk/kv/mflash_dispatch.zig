//! MFlashKV high-level paged attention dispatchers (`attendPagedSelection*`, `preparePagedVerify`,
//! `qsaPagedDecode*`) and portable MLX compact attention fallback (`attendCompact`).

const std = @import("std");
const builtin = @import("builtin");
const mlx = @import("../../mlx/ffi.zig");
const crt = @import("../util/crt.zig");
const mflash_planner = @import("mflash_planner.zig");
const mflash_slab = @import("mflash_slab.zig");
const sparse_decode = @import("../blocks/attention/sparse_block/decode.zig");
const pager_mod = @import("mflash_pager.zig");

const MFlashKvPager = pager_mod.MFlashKvPager;
const BlockGeometry = mflash_slab.BlockGeometry;
const GatheredKV = mflash_slab.GatheredKV;
const BlockKey = mflash_planner.BlockKey;
const BlockAsk = mflash_planner.BlockAsk;
const INVALID_SLOT = mflash_planner.INVALID_SLOT;
const noteWarmupSync = pager_mod.noteWarmupSync;

pub fn canUseDirectSlabKernel(q: mlx.mlx_array, geom: BlockGeometry, kb: usize, s: mlx.mlx_stream) bool {
    if (comptime builtin.os.tag != .macos) return false;
    const qs = mlx.getShape(q);
    return mlx.streamIsGpu(s) and
        geom.dtype == .bfloat16 and
        mlx.mlx_array_dtype(q) == .bfloat16 and
        geom.head_dim == 256 and
        geom.v_head_dim == 256 and
        qs[3] == 256 and
        kb >= 8 and
        geom.block_tokens > 0 and
        @rem(32, geom.block_tokens) == 0 and
        geom.h_kv > 0 and
        @rem(@as(u32, @intCast(qs[1])), geom.h_kv) == 0 and
        @divTrunc(@as(u32, @intCast(qs[1])), geom.h_kv) <= 32;
}
/// Attend `q [1, H_q, 1, D]` over compact gathered `k`/`v [1, H_kv, sel * block_tokens + tail_len, D]`.
/// Uses `sparse_decode.attend` with ascending identity picks `[0..sel-1]` when eligible so output
/// is 100% bit-exact to full in-RAM `sparse_decode.attend`, falling back cleanly to exact MLX SDPA.
pub fn attendCompact(
    s: mlx.mlx_stream,
    allocator: std.mem.Allocator,
    q: mlx.mlx_array,
    gathered: *const GatheredKV,
    block_tokens: c_int,
    attn_scale: f32,
) !mlx.mlx_array {
    const ks = mlx.getShape(gathered.k);
    const vs = mlx.getShape(gathered.v);
    if (gathered.selected_blocks >= 8 and
        gathered.tail_len < @as(usize, @intCast(block_tokens)) and
        ks[3] == 256 and vs[3] == 256 and
        mlx.mlx_array_dtype(q) == .bfloat16 and
        mlx.mlx_array_dtype(gathered.k) == .bfloat16 and
        mlx.mlx_array_dtype(gathered.v) == .bfloat16 and
        block_tokens > 0 and @rem(32, block_tokens) == 0)
    {
        var stack_ids: [2048]i32 = undefined;
        const ids: []i32 = if (gathered.selected_blocks <= stack_ids.len)
            stack_ids[0..gathered.selected_blocks]
        else
            try allocator.alloc(i32, gathered.selected_blocks);
        defer if (gathered.selected_blocks > stack_ids.len) allocator.free(ids);
        for (ids, 0..) |*slot, i| slot.* = @intCast(i);

        const b_shape = [_]c_int{ 1, 1, @intCast(gathered.selected_blocks) };
        const id_blocks = mlx.mlx_array_new_data(ids.ptr, &b_shape, 3, .int32);
        defer _ = mlx.mlx_array_free(id_blocks);
        if (try sparse_decode.attend(s, q, gathered.k, gathered.v, id_blocks, block_tokens, attn_scale)) |out| {
            return out;
        }
    }

    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    const none_mask = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(none_mask);
    try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&out, q, gathered.k, gathered.v, attn_scale, "", none_mask, .{ .ctx = null }, false, s));
    return out;
}

/// Optional hardware-accelerated paged GPU-LUT attention hook (e.g. M5 NAX `msv_qsa_nax_paged_split`).
pub const PagedGpuLutAttendFn = *const fn (
    s: mlx.mlx_stream,
    q: mlx.mlx_array,
    slab_k: mlx.mlx_array,
    slab_v: mlx.mlx_array,
    tail_k: mlx.mlx_array,
    tail_v: mlx.mlx_array,
    lut: mlx.mlx_array,
    blocks: mlx.mlx_array,
    ratio: c_int,
    attn_scale: f32,
    has_cold: bool,
) anyerror!?mlx.mlx_array;

/// Attend one decode query (`q [1, H_q, 1..15, D]`) over selected logical KV blocks (`blocks [1, S, kb]` int32)
/// backed by `MFlashKvPager` (persistent GPU slab + NVMe backing).
///
/// Serves BOTH native block-sparse Qwen 4 QSA (`block_tokens = 4`) and universal dense-model MSA2
/// (`block_tokens = 16`, `gated_attention.zig` / `decoder_attention.zig` / `msa2.zig`).
/// Returns `null` when unsupported (caller keeps stock in-RAM arm).
pub fn attendPagedSelection(
    pager: *MFlashKvPager,
    history_id: u32,
    layer: u16,
    next_prefetch_layer: ?u16,
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    blocks: mlx.mlx_array,
    block_tokens: c_int,
    attn_scale: f32,
    kv_base_tokens: usize,
    spilled_blocks_out: *u32,
    block_tokens_out: *u32,
    s: mlx.mlx_stream,
) !?mlx.mlx_array {
    return attendPagedSelectionWithFastLut(
        pager,
        history_id,
        layer,
        next_prefetch_layer,
        q,
        k,
        v,
        blocks,
        block_tokens,
        attn_scale,
        kv_base_tokens,
        spilled_blocks_out,
        block_tokens_out,
        null,
        s,
    );
}

pub fn attendPagedSelectionWithFastLut(
    pager: *MFlashKvPager,
    history_id: u32,
    layer: u16,
    next_prefetch_layer: ?u16,
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    blocks: mlx.mlx_array,
    block_tokens: c_int,
    attn_scale: f32,
    kv_base_tokens: usize,
    spilled_blocks_out: *u32,
    block_tokens_out: *u32,
    fast_lut_fn: ?PagedGpuLutAttendFn,
    s: mlx.mlx_stream,
) !?mlx.mlx_array {
    if (block_tokens <= 0 or q.ctx == null or k.ctx == null or v.ctx == null or blocks.ctx == null) return null;
    if (mlx.mlx_array_ndim(q) != 4 or mlx.mlx_array_ndim(k) != 4 or mlx.mlx_array_ndim(blocks) != 3) return null;
    const qs = mlx.getShape(q);
    const ks = mlx.getShape(k);
    const vs = mlx.getShape(v);
    const bs = mlx.getShape(blocks);
    if (qs[0] != 1 or qs[2] < 1 or qs[2] >= 16 or ks[0] != 1 or bs[0] != 1 or bs[1] != qs[2]) return null;
    const dt = mlx.mlx_array_dtype(k);
    if (mlx.mlx_array_dtype(v) != dt) return null;
    if (dt != .bfloat16 and dt != .float16 and dt != .float32) return null;
    if (mlx.mlx_array_dtype(blocks) != .int32) return null;

    const seq_u: usize = @intCast(qs[2]);
    const ratio_u: u32 = @intCast(block_tokens);
    const local_kv: usize = @intCast(ks[2]);
    const total_kv: usize = kv_base_tokens + local_kv;
    if (total_kv < seq_u) return null;
    const nb: u32 = @intCast(total_kv / ratio_u);
    const spill_nb: u32 = if (seq_u > 1)
        @min(nb, @as(u32, @intCast((total_kv - seq_u) / ratio_u)))
    else
        nb;
    if (spill_nb == 0) return null;

    const geom: BlockGeometry = .{
        .h_kv = @intCast(ks[1]),
        .block_tokens = ratio_u,
        .head_dim = @intCast(ks[3]),
        .v_head_dim = @intCast(vs[3]),
        .dtype = dt,
    };

    const kb: usize = @intCast(bs[2]);

    // Ultra-fast single-lock steady-state path: when already spilled and no batch spill is due,
    // skip 5 redundant mutex locks + HashMap lookups and go straight into Resident/Async GPU-LUT!
    const batch_tokens: u32 = @max(pager.decode_spill_batch_tokens, ratio_u);
    const batch_blocks: u32 = @max(@as(u32, 1), batch_tokens / ratio_u);
    const caller_spilled = spilled_blocks_out.*;
    if (caller_spilled >= 8 and spill_nb < caller_spilled + batch_blocks) {
        const spilled_tok_fast: usize = @as(usize, caller_spilled) * @as(usize, ratio_u);
        if (spilled_tok_fast >= kv_base_tokens) {
            const recent_len_f: usize = total_kv - spilled_tok_fast;
            var rk_f = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(rk_f);
            var rv_f = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(rv_f);
            var rko: ?mlx.mlx_array = null;
            var rvo: ?mlx.mlx_array = null;
            if (recent_len_f > 0) {
                const rel_start: c_int = @intCast(spilled_tok_fast - kv_base_tokens);
                const rel_end: c_int = @intCast(local_kv);
                if (rel_start == 0) {
                    // Already shed cleanly to `[spilled_tok_fast..total_kv)`: zero-copy pass-through!
                    rko = k;
                    rvo = v;
                } else {
                    const st = [_]c_int{ 1, 1, 1, 1 };
                    try mlx.check(mlx.mlx_slice(&rk_f, k, &[_]c_int{ 0, 0, rel_start, 0 }, 4, &[_]c_int{ 1, ks[1], rel_end, ks[3] }, 4, &st, 4, s));
                    try mlx.check(mlx.mlx_slice(&rv_f, v, &[_]c_int{ 0, 0, rel_start, 0 }, 4, &[_]c_int{ 1, vs[1], rel_end, vs[3] }, 4, &st, 4, s));
                    rko = rk_f;
                    rvo = rv_f;
                }
            }
            if (try pager.tryAttendFastSteadyGpuLut(history_id, layer, q, blocks, rko, rvo, caller_spilled, kb, block_tokens, attn_scale, fast_lut_fn, s)) |out| {
                return out;
            }
        }
    }

    pager.noteLayerKb(history_id, layer, @intCast(kb));

    const prev_spilled = @min(spilled_blocks_out.*, pager.spilledBlocks(history_id, layer));
    // Zero-overhead passthrough when total KV across all layers fits comfortably within `--mflash-kv-ram`
    // (and nothing has been spilled yet): avoids SSD writes and LUT indirection on short 2K-8K prompts!
    if (prev_spilled == 0 and pager.async_gpu_lut) {
        const eb: u64 = geom.elemBytes() catch 2;
        const est_kv_bytes: u64 = @as(u64, total_kv) * @as(u64, geom.h_kv) * @as(u64, geom.head_dim + geom.v_head_dim) * eb * pager.estimatedLayerCount(history_id);
        if (est_kv_bytes <= pager.ram_budget_bytes) return null;
    }
    const history_shared = pager.isHistoryShared(history_id);
    const need_initial_spill = prev_spilled == 0 and spill_nb > 0 and !history_shared;
    const need_batch_spill = prev_spilled > 0 and spill_nb >= prev_spilled + batch_blocks and !history_shared;
    if (need_initial_spill or need_batch_spill) {
        const delta = spill_nb - prev_spilled;
        // Keep decode-time incremental batches hot (preserving resident layers & local recency);
        // bulk initial spills install hot ONLY when they fit cleanly without hoarding cold blocks
        // across overcommitted contexts (if `delta > 4 * kb`, require room for all paged layers).
        const install_hot = if (prev_spilled > 0 and delta <= 32)
            true
        else if (prev_spilled == 0 and delta > kb * 4)
            pager.canInstallAllLayersWithoutEviction(delta, 10, geom)
        else
            pager.canInstallWithoutEviction(delta, geom);
        _ = pager.spillCompletedBlocks(
            history_id,
            layer,
            k,
            v,
            ratio_u,
            prev_spilled,
            spill_nb,
            kv_base_tokens,
            install_hot,
            s,
        ) catch return null;
        spilled_blocks_out.* = spill_nb;
        block_tokens_out.* = ratio_u;
    }

    const spilled_now = @min(spilled_blocks_out.*, pager.spilledBlocks(history_id, layer));
    const spilled_tok_abs: usize = @as(usize, spilled_now) * @as(usize, ratio_u);
    if (spilled_tok_abs < kv_base_tokens) return null;
    const recent_len: usize = total_kv - spilled_tok_abs;
    var recent_k = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(recent_k);
    var recent_v = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(recent_v);
    if (recent_len > 0) {
        const rel_start: c_int = @intCast(spilled_tok_abs - kv_base_tokens);
        const rel_end: c_int = @intCast(local_kv);
        const st = [_]c_int{ 1, 1, 1, 1 };
        try mlx.check(mlx.mlx_slice(&recent_k, k, &[_]c_int{ 0, 0, rel_start, 0 }, 4, &[_]c_int{ 1, ks[1], rel_end, ks[3] }, 4, &st, 4, s));
        try mlx.check(mlx.mlx_slice(&recent_v, v, &[_]c_int{ 0, 0, rel_start, 0 }, 4, &[_]c_int{ 1, vs[1], rel_end, vs[3] }, 4, &st, 4, s));
    }
    const rk_opt: ?mlx.mlx_array = if (recent_len > 0) recent_k else null;
    const rv_opt: ?mlx.mlx_array = if (recent_len > 0) recent_v else null;

    // Fast path #2 (Zero-Sync Resident or Zero-Stall Async GPU-LUT): unified single-lock path!
    if (try pager.tryAttendFastSteadyGpuLut(history_id, layer, q, blocks, rk_opt, rv_opt, spilled_now, kb, block_tokens, attn_scale, fast_lut_fn, s)) |out| {
        return out;
    }

    var b_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b_c);
    const ev_t0 = crt.monotonicNs();
    try mlx.check(mlx.mlx_contiguous(&b_c, blocks, false, s));
    try mlx.check(mlx.mlx_array_eval(b_c));
    {
        pager.mutex.lockUncancelable(pager.io);
        pager.counters.gpu_eval_wait_ns += crt.monotonicNs() -| ev_t0;
        pager.counters.host_evals_count += 1;
        pager.mutex.unlock(pager.io);
    }
    const b_ptr = mlx.mlx_array_data_int32(b_c) orelse return null;
    const block_ids = b_ptr[0 .. seq_u * kb];

    // Fast path #1 (Zero-Copy Persistent GPU Slab + Miss-Delta NVMe Fetch):
    // Fetches ONLY cold NVMe misses into gpu_slab and dispatches fused 2-pass `attendPaged`!
    if (pager.tryAttendDirectSlab(history_id, layer, next_prefetch_layer, q, block_ids, seq_u, kb, nb, spilled_now, geom, rk_opt, rv_opt, block_tokens, attn_scale, s) catch |err| switch (err) {
        error.NvmeReadFailed => return err,
        else => null,
    }) |out| {
        return out;
    }
    if (seq_u > 1) return null;

    // General fallback (non-bf16, head_dim != 256, n_sel < 8, or slab < 1 wave):
    // Flush any deferred decode blocks first so `gatherSelectedBlocks` covers all `[0 .. nb)`.
    if (nb > spilled_now and !history_shared) {
        const delta = nb - spilled_now;
        const install_hot = (spilled_now > 0 and delta <= 32) or pager.canInstallWithoutEviction(delta, geom);
        _ = pager.spillCompletedBlocks(
            history_id,
            layer,
            k,
            v,
            ratio_u,
            spilled_now,
            nb,
            kv_base_tokens,
            install_hot,
            s,
        ) catch return null;
        spilled_blocks_out.* = nb;
        block_tokens_out.* = ratio_u;
    }

    const full_tok_abs: usize = @as(usize, nb) * @as(usize, ratio_u);
    const tail_len: usize = total_kv - full_tok_abs;
    var tail_k = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tail_k);
    var tail_v = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tail_v);
    if (tail_len > 0) {
        const rel_start: c_int = @intCast(full_tok_abs - kv_base_tokens);
        const rel_end: c_int = @intCast(local_kv);
        const st = [_]c_int{ 1, 1, 1, 1 };
        try mlx.check(mlx.mlx_slice(&tail_k, k, &[_]c_int{ 0, 0, rel_start, 0 }, 4, &[_]c_int{ 1, ks[1], rel_end, ks[3] }, 4, &st, 4, s));
        try mlx.check(mlx.mlx_slice(&tail_v, v, &[_]c_int{ 0, 0, rel_start, 0 }, 4, &[_]c_int{ 1, vs[1], rel_end, vs[3] }, 4, &st, 4, s));
    }
    const tk_opt: ?mlx.mlx_array = if (tail_len > 0) tail_k else null;
    const tv_opt: ?mlx.mlx_array = if (tail_len > 0) tail_v else null;

    var gathered = pager.gatherSelectedBlocks(
        history_id,
        layer,
        block_ids,
        ratio_u,
        @intCast(ks[1]),
        @intCast(ks[3]),
        @intCast(vs[3]),
        dt,
        tk_opt,
        tv_opt,
        s,
    ) catch return null;
    defer gathered.deinit();

    if (next_prefetch_layer) |next_l| {
        _ = pager.submitSpeculativePrefetchFromHistory(history_id, next_l) catch false;
    }

    return try attendCompact(s, pager.allocator, q, &gathered, block_tokens, attn_scale);
}

/// Compact paged KV + remapped block table for multi-token verify (`2 <= S < 16`) backed by
/// `MFlashKvPager`. Rows `[0 .. U * block_tokens)` hold the deduplicated union of selected
/// spilled blocks gathered on GPU from `gpu_slab`, followed by the RAM-resident recent suffix
/// `[spilled_now * block_tokens .. total_kv)` (covering every verify row's ragged tail).
/// Because the mapping preserves strict ascending block order and bottom-right tail alignment,
/// `qsaSlotAttn` / fused NAX split-K `qsaSparseAttn` executes verbatim with zero `.metal` changes.
pub const PagedVerifyView = struct {
    k: mlx.mlx_array = .{ .ctx = null },
    v: mlx.mlx_array = .{ .ctx = null },
    blocks: mlx.mlx_array = .{ .ctx = null },

    pub fn deinit(self: *PagedVerifyView) void {
        if (self.k.ctx != null) _ = mlx.mlx_array_free(self.k);
        if (self.v.ctx != null) _ = mlx.mlx_array_free(self.v);
        if (self.blocks.ctx != null) _ = mlx.mlx_array_free(self.blocks);
        self.k = .{ .ctx = null };
        self.v = .{ .ctx = null };
        self.blocks = .{ .ctx = null };
    }
};

fn u32Less(_: void, a: u32, b: u32) bool {
    return a < b;
}

fn findSortedU32(sorted: []const u32, target: u32) ?usize {
    var lo: usize = 0;
    var hi: usize = sorted.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const v = sorted[mid];
        if (v == target) return mid;
        if (v < target) lo = mid + 1 else hi = mid;
    }
    return null;
}

/// Prepare a compact virtual KV view + remapped block IDs for multi-token QSA verify (`S >= 2`)
/// backed by `MFlashKvPager`. Spills only committed blocks strictly below the verify window's
/// earliest tail (`c0 = (total_kv - S + 1) / ratio`), so speculative rollback of rejected draft
/// tokens never invalidates spilled NVMe blocks. Returns `null` when unsupported or unspilled.
pub fn preparePagedVerify(
    pager: *MFlashKvPager,
    history_id: u32,
    layer: u16,
    next_prefetch_layer: ?u16,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    blocks: mlx.mlx_array,
    seq_len: c_int,
    block_tokens: c_int,
    kv_base_tokens: usize,
    spilled_blocks_out: *u32,
    block_tokens_out: *u32,
    s: mlx.mlx_stream,
) !?PagedVerifyView {
    if (seq_len < 2 or block_tokens <= 0 or k.ctx == null or v.ctx == null or blocks.ctx == null) return null;
    if (mlx.mlx_array_ndim(k) != 4 or mlx.mlx_array_ndim(v) != 4 or mlx.mlx_array_ndim(blocks) != 3) return null;
    const ks = mlx.getShape(k);
    const vs = mlx.getShape(v);
    const bs = mlx.getShape(blocks);
    if (ks[0] != 1 or vs[0] != 1 or bs[0] != 1 or bs[1] != seq_len or bs[2] <= 0) return null;
    const dt = mlx.mlx_array_dtype(k);
    if (mlx.mlx_array_dtype(v) != dt) return null;
    if (dt != .bfloat16 and dt != .float16 and dt != .float32) return null;
    if (mlx.mlx_array_dtype(blocks) != .int32) return null;

    const ratio_u: u32 = @intCast(block_tokens);
    const seq_u: usize = @intCast(seq_len);
    const local_kv: usize = @intCast(ks[2]);
    const total_kv: usize = kv_base_tokens + local_kv;
    if (total_kv <= seq_u) return null;
    const nb: u32 = @intCast(total_kv / ratio_u);
    const p0: usize = total_kv - seq_u;
    // Floor at `p0 / ratio` so every draft token `[p0 .. total_kv)` (and every verify row's
    // ragged tail) stays inside `recent_k`/`recent_v` and speculative rollback never rewinds NVMe.
    const safe_spill_nb: u32 = @min(nb, @as(u32, @intCast(p0 / ratio_u)));
    if (safe_spill_nb == 0) return null;

    const geom: BlockGeometry = .{
        .h_kv = @intCast(ks[1]),
        .block_tokens = ratio_u,
        .head_dim = @intCast(ks[3]),
        .v_head_dim = @intCast(vs[3]),
        .dtype = dt,
    };

    const kb: usize = @intCast(bs[2]);
    pager.noteLayerKb(history_id, layer, @intCast(kb));

    const prev_spilled = @min(spilled_blocks_out.*, pager.spilledBlocks(history_id, layer));
    if (prev_spilled == 0 and pager.async_gpu_lut) {
        const eb: u64 = geom.elemBytes() catch 2;
        const est_kv_bytes: u64 = @as(u64, total_kv) * @as(u64, geom.h_kv) * @as(u64, geom.head_dim + geom.v_head_dim) * eb * pager.estimatedLayerCount(history_id);
        if (est_kv_bytes <= pager.ram_budget_bytes) return null;
    }
    const batch_tokens: u32 = @max(pager.decode_spill_batch_tokens, ratio_u);
    const batch_blocks: u32 = @max(@as(u32, 1), batch_tokens / ratio_u);
    const history_shared = pager.isHistoryShared(history_id);
    const need_initial_spill = prev_spilled == 0 and safe_spill_nb > 0 and !history_shared;
    const need_batch_spill = prev_spilled > 0 and safe_spill_nb >= prev_spilled + batch_blocks and !history_shared;
    if (need_initial_spill or need_batch_spill) {
        const delta = safe_spill_nb - prev_spilled;
        const install_hot = (prev_spilled > 0 and delta <= 32) or pager.canInstallWithoutEviction(delta, geom);
        _ = pager.spillCompletedBlocks(
            history_id,
            layer,
            k,
            v,
            ratio_u,
            prev_spilled,
            safe_spill_nb,
            kv_base_tokens,
            install_hot,
            s,
        ) catch return null;
        spilled_blocks_out.* = safe_spill_nb;
        block_tokens_out.* = ratio_u;
    }

    const spilled_now = @min(spilled_blocks_out.*, pager.spilledBlocks(history_id, layer));
    if (spilled_now == 0) return null;
    const spilled_tok_abs: usize = @as(usize, spilled_now) * @as(usize, ratio_u);
    if (spilled_tok_abs < kv_base_tokens or spilled_tok_abs >= total_kv) return null;
    const recent_len: usize = total_kv - spilled_tok_abs;
    if (recent_len < seq_u) return null;

    var recent_k = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(recent_k);
    var recent_v = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(recent_v);
    {
        const rel_start: c_int = @intCast(spilled_tok_abs - kv_base_tokens);
        const rel_end: c_int = @intCast(local_kv);
        const st = [_]c_int{ 1, 1, 1, 1 };
        try mlx.check(mlx.mlx_slice(&recent_k, k, &[_]c_int{ 0, 0, rel_start, 0 }, 4, &[_]c_int{ 1, ks[1], rel_end, ks[3] }, 4, &st, 4, s));
        try mlx.check(mlx.mlx_slice(&recent_v, v, &[_]c_int{ 0, 0, rel_start, 0 }, 4, &[_]c_int{ 1, vs[1], rel_end, vs[3] }, 4, &st, 4, s));
    }

    var b_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b_c);
    const ev_t0 = crt.monotonicNs();
    try mlx.check(mlx.mlx_contiguous(&b_c, blocks, false, s));
    try mlx.check(mlx.mlx_array_eval(b_c));
    {
        pager.mutex.lockUncancelable(pager.io);
        pager.counters.gpu_eval_wait_ns += crt.monotonicNs() -| ev_t0;
        pager.counters.host_evals_count += 1;
        pager.mutex.unlock(pager.io);
    }
    const b_ptr = mlx.mlx_array_data_int32(b_c) orelse return null;
    const total_b_elems = seq_u * kb;
    const b_slice = b_ptr[0..total_b_elems];

    // Collect sorted deduplicated union of spilled block IDs (< spilled_now) across all S verify rows,
    // plus the last row's spilled IDs for cross-layer speculative prefetch history.
    var raw_spilled: std.ArrayList(u32) = .empty;
    defer raw_spilled.deinit(pager.allocator);
    try raw_spilled.ensureTotalCapacity(pager.allocator, total_b_elems);
    var last_row_spilled: std.ArrayList(i32) = .empty;
    defer last_row_spilled.deinit(pager.allocator);
    try last_row_spilled.ensureTotalCapacity(pager.allocator, kb);
    const last_row_off = (seq_u - 1) * kb;
    for (b_slice, 0..) |raw_bid, idx| {
        if (raw_bid < 0) continue;
        const bid: u32 = @intCast(raw_bid);
        if (bid < spilled_now) {
            raw_spilled.appendAssumeCapacity(bid);
            if (idx >= last_row_off) last_row_spilled.appendAssumeCapacity(raw_bid);
        }
    }
    std.sort.pdq(u32, raw_spilled.items, {}, u32Less);
    var unique_len: usize = 0;
    for (raw_spilled.items) |bid| {
        if (unique_len == 0 or raw_spilled.items[unique_len - 1] != bid) {
            raw_spilled.items[unique_len] = bid;
            unique_len += 1;
        }
    }
    const unique_bids = raw_spilled.items[0..unique_len];

    // Remap [1, S, kb] logical block IDs -> virtual block IDs [0..U) (spilled union) and [U..U+recent_nb).
    const blocks_virt_host = try pager.allocator.alloc(i32, total_b_elems);
    defer pager.allocator.free(blocks_virt_host);
    const u_i32: i32 = @intCast(unique_len);
    const spilled_i32: i32 = @intCast(spilled_now);
    const nb_i32: i32 = @intCast(nb);
    for (b_slice, 0..) |raw_bid, idx| {
        if (raw_bid < 0 or raw_bid >= nb_i32) {
            blocks_virt_host[idx] = std.math.maxInt(i32);
        } else if (raw_bid < spilled_i32) {
            const mapped = findSortedU32(unique_bids, @intCast(raw_bid)) orelse return null;
            blocks_virt_host[idx] = @intCast(mapped);
        } else {
            blocks_virt_host[idx] = u_i32 + (raw_bid - spilled_i32);
        }
    }
    const b_shape = [_]c_int{ 1, seq_len, @intCast(kb) };
    const blocks_virt_arr = mlx.mlx_array_new_data(blocks_virt_host.ptr, &b_shape, 3, .int32);
    errdefer _ = mlx.mlx_array_free(blocks_virt_arr);

    if (unique_len == 0) {
        var kv_k = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(kv_k);
        var kv_v = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(kv_v);
        try mlx.check(mlx.mlx_array_set(&kv_k, recent_k));
        try mlx.check(mlx.mlx_array_set(&kv_v, recent_v));
        return .{ .k = kv_k, .v = kv_v, .blocks = blocks_virt_arr };
    }

    // Check if unique_len fits inside `gpu_slab` (fast GPU `mlx_take_axis` path; always true for >=64MB).
    var use_gpu_slab_path = false;
    var k_hist_virt = mlx.mlx_array_new();
    defer if (k_hist_virt.ctx != null) {
        _ = mlx.mlx_array_free(k_hist_virt);
    };
    var v_hist_virt = mlx.mlx_array_new();
    defer if (v_hist_virt.ctx != null) {
        _ = mlx.mlx_array_free(v_hist_virt);
    };

    {
        pager.mutex.lockUncancelable(pager.io);
        defer pager.mutex.unlock(pager.io);

        if (pager.gpu_slab) |*slab| {
            if (slab.matchesGeom(geom) and unique_len <= slab.block_cap) {
                const meta = pager.layers.getPtr(.{ .history_id = history_id, .layer = layer }) orelse return null;
                const cur_gen = slab.planner.currentGeneration(history_id);

                pager.finishPendingRelocateLocked(false);
                var synced_gpu = pager.finishPendingPrefetchLocked(s);
                pager.finishPendingWriteLocked();

                const u_slots = try pager.allocator.alloc(i32, unique_len);
                defer pager.allocator.free(u_slots);

                var plan_seq_after: u64 = slab.planner.plan_seq;
                if (meta.all_resident and meta.host_lut.items.len >= spilled_now) {
                    for (unique_bids, 0..) |bid, i| {
                        const sl = meta.host_lut.items[bid];
                        if (sl < 0) return null;
                        u_slots[i] = sl;
                    }
                    pager.counters.hits += unique_len;
                    pager.counters.gpu_lut_steps += 1;
                } else {
                    pager.scratch_asks.clearRetainingCapacity();
                    try pager.scratch_asks.ensureTotalCapacity(pager.allocator, unique_len);
                    for (unique_bids) |bid| {
                        const key: BlockKey = .{
                            .history_id = history_id,
                            .layer = layer,
                            .block_id = bid,
                            .generation = cur_gen,
                        };
                        const lba = slab.lookupLba(key) orelse return error.BlockNotSpilled;
                        pager.scratch_asks.appendAssumeCapacity(.{ .key = key, .ssd_block_id = lba });
                    }
                    const pt0 = crt.monotonicNs();
                    var plan = try slab.planner.planLayer(pager.scratch_asks.items);
                    pager.counters.plan_ns += crt.monotonicNs() -| pt0;
                    defer plan.deinit(pager.allocator);
                    pager.reconcileResidencyAfterEvictionsLocked(slab);
                    var dirty_wb = try pager.captureDirtyEvictionsFromMissesLocked(slab, plan.misses);
                    errdefer dirty_wb.deinit(pager.allocator);
                    try pager.fetchPlanMissesIntoSlabLocked(slab, plan.misses, s, &synced_gpu);
                    try pager.submitDirtyWritebackLocked(slab, &dirty_wb, false);

                    pager.counters.hits += plan.distinct_hits;
                    pager.counters.protected_hits += plan.distinct_protected_hits;
                    pager.counters.spec_prefetch_hits += plan.distinct_spec_hits;
                    pager.counters.misses += plan.misses.len;
                    pager.counters.direct_slab_steps += 1;
                    if (pager.async_gpu_lut and meta.paged_steps == 0) noteWarmupSync(history_id);
                    meta.paged_steps +|= 1;
                    plan_seq_after = slab.planner.plan_seq;
                    for (plan.slots, 0..) |sl, i| u_slots[i] = @intCast(sl);
                }

                meta.last_selected.clearRetainingCapacity();
                try meta.last_selected.appendSlice(pager.allocator, last_row_spilled.items);

                // Gather `[1, h_kv, U * ratio, head_dim]` purely on GPU from `slab.k`/`slab.v` (zero CPU KV copy).
                const u_shape = [_]c_int{@intCast(unique_len)};
                const u_slots_arr = mlx.mlx_array_new_data(u_slots.ptr, &u_shape, 1, .int32);
                defer _ = mlx.mlx_array_free(u_slots_arr);

                const slab_k_5d_sh = [_]c_int{ 1, @intCast(geom.h_kv), @intCast(slab.block_cap), @intCast(ratio_u), @intCast(geom.head_dim) };
                const slab_v_5d_sh = [_]c_int{ 1, @intCast(geom.h_kv), @intCast(slab.block_cap), @intCast(ratio_u), @intCast(geom.v_head_dim) };
                var sk5 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(sk5);
                var sv5 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(sv5);
                try mlx.check(mlx.mlx_reshape(&sk5, slab.k, &slab_k_5d_sh, 5, s));
                try mlx.check(mlx.mlx_reshape(&sv5, slab.v, &slab_v_5d_sh, 5, s));

                var kt5 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(kt5);
                var vt5 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(vt5);
                try mlx.check(mlx.mlx_take_axis(&kt5, sk5, u_slots_arr, 2, s));
                try mlx.check(mlx.mlx_take_axis(&vt5, sv5, u_slots_arr, 2, s));

                const kh_sh = [_]c_int{ 1, @intCast(geom.h_kv), @intCast(unique_len * ratio_u), @intCast(geom.head_dim) };
                const vh_sh = [_]c_int{ 1, @intCast(geom.h_kv), @intCast(unique_len * ratio_u), @intCast(geom.v_head_dim) };
                try mlx.check(mlx.mlx_reshape(&k_hist_virt, kt5, &kh_sh, 4, s));
                try mlx.check(mlx.mlx_reshape(&v_hist_virt, vt5, &vh_sh, 4, s));

                // Protect reused slab slots until GPU finishes reading `slab.k`/`slab.v` for this gather.
                pager.recordAttendOutLocked(k_hist_virt, plan_seq_after);
                pager.recordAttendOutLocked(v_hist_virt, plan_seq_after);

                if (!meta.all_resident) {
                    pager.maybeSubmitLbaRelocateLocked(slab, meta, history_id, layer, cur_gen) catch {};
                    if (next_prefetch_layer) |cand| {
                        var target_prefetch: ?u16 = null;
                        if (pager.layers.get(.{ .history_id = history_id, .layer = cand })) |cand_meta| {
                            if (!cand_meta.all_resident and cand_meta.last_selected.items.len > 0 and cand_meta.spilled_blocks > 0) {
                                target_prefetch = cand;
                            }
                        }
                        if (target_prefetch == null) {
                            target_prefetch = pager.findNextPagedLayerLocked(history_id, layer);
                        }
                        if (target_prefetch) |next_l| {
                            if (pager.layers.get(.{ .history_id = history_id, .layer = next_l })) |next_meta| {
                                _ = pager.submitSpeculativePrefetchLocked(history_id, next_l, next_meta.last_selected.items) catch false;
                            }
                        }
                    }
                }
                use_gpu_slab_path = true;
            }
        }
    }

    if (!use_gpu_slab_path) {
        // Fallback when `unique_len > slab.block_cap` (e.g., 16MB slab with wide S=6 verify):
        // gather selected blocks into a compact host-backed tensor + concat `recent_k`/`recent_v`.
        const uid_i32 = try pager.allocator.alloc(i32, unique_len);
        defer pager.allocator.free(uid_i32);
        for (unique_bids, 0..) |bid, i| uid_i32[i] = @intCast(bid);
        var gathered = pager.gatherSelectedBlocks(
            history_id,
            layer,
            uid_i32,
            ratio_u,
            @intCast(ks[1]),
            @intCast(ks[3]),
            @intCast(vs[3]),
            dt,
            recent_k,
            recent_v,
            s,
        ) catch return null;
        if (next_prefetch_layer) |next_l| {
            _ = pager.submitSpeculativePrefetchFromHistory(history_id, next_l) catch false;
        }
        const res_k = gathered.k;
        const res_v = gathered.v;
        gathered.k = .{ .ctx = null };
        gathered.v = .{ .ctx = null };
        return .{ .k = res_k, .v = res_v, .blocks = blocks_virt_arr };
    }

    // Concatenate `[k_hist_virt, recent_k]` and `[v_hist_virt, recent_v]` along token axis 2.
    var k_virt = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(k_virt);
    var v_virt = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(v_virt);
    {
        const k_parts = [_]mlx.mlx_array{ k_hist_virt, recent_k };
        const k_vec = mlx.mlx_vector_array_new_data(&k_parts, 2);
        defer _ = mlx.mlx_vector_array_free(k_vec);
        try mlx.check(mlx.mlx_concatenate_axis(&k_virt, k_vec, 2, s));

        const v_parts = [_]mlx.mlx_array{ v_hist_virt, recent_v };
        const v_vec = mlx.mlx_vector_array_new_data(&v_parts, 2);
        defer _ = mlx.mlx_vector_array_free(v_vec);
        try mlx.check(mlx.mlx_concatenate_axis(&v_virt, v_vec, 2, s));
    }
    return .{ .k = k_virt, .v = v_virt, .blocks = blocks_virt_arr };
}

/// Live NVMe-paged native QSA decode arm (`seq_len == 1`, dense KV, exact `qsa_blocks` from Qwen 4's
/// native QSA indexer). Forwarding wrapper around `attendPagedSelection`.
pub fn qsaPagedDecodeWithFastLut(
    pager: *MFlashKvPager,
    history_id: u32,
    layer: u16,
    next_prefetch_layer: ?u16,
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    blocks: mlx.mlx_array,
    ratio: c_int,
    attn_scale: f32,
    kv_base_tokens: usize,
    spilled_blocks_out: *u32,
    block_tokens_out: *u32,
    fast_lut_fn: ?PagedGpuLutAttendFn,
    s: mlx.mlx_stream,
) !?mlx.mlx_array {
    return attendPagedSelectionWithFastLut(
        pager,
        history_id,
        layer,
        next_prefetch_layer,
        q,
        k,
        v,
        blocks,
        ratio,
        attn_scale,
        kv_base_tokens,
        spilled_blocks_out,
        block_tokens_out,
        fast_lut_fn,
        s,
    );
}

pub fn qsaPagedDecode(
    pager: *MFlashKvPager,
    history_id: u32,
    layer: u16,
    next_prefetch_layer: ?u16,
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    blocks: mlx.mlx_array,
    ratio: c_int,
    attn_scale: f32,
    kv_base_tokens: usize,
    spilled_blocks_out: *u32,
    block_tokens_out: *u32,
    s: mlx.mlx_stream,
) !?mlx.mlx_array {
    return attendPagedSelection(
        pager,
        history_id,
        layer,
        next_prefetch_layer,
        q,
        k,
        v,
        blocks,
        ratio,
        attn_scale,
        kv_base_tokens,
        spilled_blocks_out,
        block_tokens_out,
        s,
    );
}

// ── Process-global lazy shared pager (only allocated when --mflash-kv-ram > 0) ──

