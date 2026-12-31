//! QSA sparse attention over the selected blocks (`qsaSparseAttn`): the tile, row and slot kernels and their merge.

const std = @import("std");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const device = @import("../../../mlx/device.zig");
const mlx = @import("../../../mlx/ffi.zig");
const kv_quant = @import("../../../engines/mlx/cache/kv_quant.zig");
const log = @import("../../../sdk/util/log.zig");
const qsa_decode = @import("../../../sdk/blocks/attention/sparse_block/decode.zig");
const qsa_decode_cuda = @import("../../../sdk/blocks/attention/sparse_block/decode_cuda.zig");
const arms_mod = @import("arms.zig");
const transformer = @import("../../../engines/mlx/transformer.zig");
const ProfClock = @import("../../../engines/mlx/diag/profile.zig").ProfClock;
const env = @import("../../../env.zig");
const KVCache = @import("../../../engines/mlx/kv/cache.zig").KVCache;
const scalarOf = @import("../../../engines/mlx/load/weights.zig").scalarOf;
const QsaCfgCache = @import("../../../mlx/kernel_cache.zig").QsaCfgCache;
const FUSED256_MIN_Q_LEN = @import("../../../sdk/blocks/attention/attn256.zig").FUSED256_MIN_Q_LEN;
const attn256Cosine = @import("../../../sdk/blocks/attention/attn256.zig").attn256Cosine;
const attn256MaxDiff = @import("../../../sdk/blocks/attention/attn256.zig").attn256MaxDiff;
const attn256RandBf16 = @import("../../../sdk/blocks/attention/attn256.zig").attn256RandBf16;
const attn256Reference = @import("../../../sdk/blocks/attention/attn256.zig").attn256Reference;
const attn256UlpBar = @import("../../../sdk/blocks/attention/attn256.zig").attn256UlpBar;
const fusedSdpa256Masked = @import("../../../sdk/blocks/attention/attn256.zig").fusedSdpa256Masked;
const qsaFusedEnabled = @import("../../../sdk/blocks/attention/attn256.zig").qsaFusedEnabled;
const DenseKVView = @import("../../../sdk/blocks/attention/kv_view.zig").DenseKVView;
const splitMaskedSdpa256 = @import("../../../sdk/blocks/attention/sdpa.zig").splitMaskedSdpa256;
const ShapeKey = @import("../../../sdk/blocks/moe/router_kernel.zig").ShapeKey;
const qwen4Standin = @import("../../../sdk/diag/standin.zig").qwen4Standin;
const standinRef = @import("../../../sdk/diag/standin.zig").standinRef;
const testRandWeightBf16 = @import("../../../sdk/testing/parity.zig").testRandWeightBf16;
const OneShotBits = @import("../../../sdk/blocks/attention/sparse_block/one_shot.zig").OneShotBits;
const QsaArmCounts = @import("arms.zig").QsaArmCounts;
const qsaWidthBucket = @import("../../../sdk/blocks/attention/sparse_block/one_shot.zig").widthBucket;
const qsaDecodeGatherAttn = @import("decode_gather.zig").qsaDecodeGatherAttn;
const qsa_gather = @import("gather.zig");
const ATTN_QSA256_KERNEL_HEADER = qsa_gather.ATTN_QSA256_KERNEL_HEADER;
const gatherQsa256 = qsa_gather.gatherQsa256;
const qsaDecodeGatherEnabled = qsa_gather.qsaDecodeGatherEnabled;
const qsaGatherBk = qsa_gather.qsaGatherBk;
const qsaGatherEnabled = qsa_gather.qsaGatherEnabled;
const qsaGatherMinKv = qsa_gather.qsaGatherMinKv;
const qsaHistoryShareEnabled = qsa_gather.qsaHistoryShareEnabled;
const qsaPrefillGatherMinKv = qsa_gather.qsaPrefillGatherMinKv;
const qsaMaskFromBlocks = @import("../../../sdk/blocks/attention/sparse_block/mask.zig").qsaMaskFromBlocks;
const headPlaceVisibility = @import("head_place.zig").headPlaceVisibility;
const HeadPlace = @import("../mtp.zig").HeadPlace;
const MTP_MAX_DEPTH = @import("../../../sdk/spec/mtp/mtp.zig").MAX_DEPTH;
const qsaMaskArm = @import("../../../sdk/blocks/attention/sparse_block/mask.zig").qsaMaskArm;
const qsaScoreSheetBudget = @import("../../../sdk/blocks/attention/sparse_block/score.zig").qsaScoreSheetBudget;
const qsaSelectKernelEnabled = @import("../../../sdk/blocks/attention/sparse_block/select.zig").qsaSelectKernelEnabled;
const qsaSelectSplitEnabled = @import("../../../sdk/blocks/attention/sparse_block/select.zig").qsaSelectSplitEnabled;
const QSA_VERIFY_GATHER_MIN_KV_DENSE = @import("verify_gather.zig").QSA_VERIFY_GATHER_MIN_KV_DENSE;
const qsaVerifyBlocksHost = @import("verify_gather.zig").qsaVerifyBlocksHost;
const qsaVerifyGatherAttn = @import("verify_gather.zig").qsaVerifyGatherAttn;
const qsaVerifyGatherEnabled = @import("verify_gather.zig").qsaVerifyGatherEnabled;
const qsaVerifyGatherMinKvFor = @import("verify_gather.zig").qsaVerifyGatherMinKvFor;

// ── Fused sparse attention at verify widths and batched decode (msv_attn_qsa256_q) ──
//
// At 2 <= S < 16 the QSA path spent ~50 dependent ops per layer and attended a fixed union
// of the S rows' selections under a mask (6x the MACs at S=6, plus a 12.6 MB slab). This is
// one dispatch: `msv_attn_qsa256` verbatim with the device K/V reads replaced by an in-kernel
// affine unpack (`qkv_attn_dec`'s dense packing). Each row sees its own blocks then its own
// ragged tail, so causality is automatic and the INT_MAX sentinels are never read. A bf16
// cache runs the same split pass with `msv_attn_qsa256`'s plain uint4 loads: the source is
// built from shared pieces, and only the prologue, the K/V loads and their bases differ per variant.
/// Shared by every variant of the split pass: tile constants.
const QSA_ATTN_CONSTS = kernelSource("plugins/qwen4_exp/kernels/qsa_attn_consts.metal");

/// Quantized variant: unpack constants (BITS is its template).
const QSA_ATTN_Q_CONSTS = kernelSource("plugins/qwen4_exp/kernels/qsa_attn_q_consts.metal");

/// Shared: the row's geometry and grid position. Both variants name their K/V inputs
/// `kq`/`vq`, so `kq_shape` is the key count in either.
const QSA_ATTN_ROW_GRID = kernelSource("plugins/qwen4_exp/kernels/qsa_attn_row_grid.metal");

/// The shared fragments read strides only through `qS`/`blS`/`kqS`/..., which each kernel's prologue
/// defines from its own inputs (these two copy the bound strides; the slot kernel derives them from `meta`).
const QSA_ATTN_Q_STRIDES = kernelSource("plugins/qwen4_exp/kernels/qsa_attn_q_strides.metal");

const QSA_ATTN_D_STRIDES = kernelSource("plugins/qwen4_exp/kernels/qsa_attn_d_strides.metal");

/// Shared: the row's visible range, its split and its block list.
const QSA_ATTN_ROW = kernelSource("plugins/qwen4_exp/kernels/qsa_attn_row.metal");

/// Quantized variant: per-head bases of the six packed arrays.
const QSA_ATTN_Q_BASES = kernelSource("plugins/qwen4_exp/kernels/qsa_attn_q_bases.metal");

/// Dense variant: per-head bases of the bf16 K and V, and whether each can take uint4
/// loads. A uint4 needs a 16-byte address: the bound pointer (which carries the view's data
/// offset, invisible to the host) and every row start. Anything else — an offset slice, a
/// padded or non-unit innermost layout — reads element by element through its strides.
const QSA_ATTN_D_BASES = kernelSource("plugins/qwen4_exp/kernels/qsa_attn_d_bases.metal");

/// Shared: staging, Q fragments, and the head of the key-tile loop.
const QSA_ATTN_TILE_OPEN = kernelSource("plugins/qwen4_exp/kernels/qsa_attn_tile_open.metal");

/// Quantized variant: K tile, unpacked in-kernel.
const QSA_ATTN_Q_KLOAD = kernelSource("plugins/qwen4_exp/kernels/qsa_attn_q_kload.metal");

/// Dense variant: K tile, read straight from the bf16 cache.
const QSA_ATTN_D_KLOAD = kernelSource("plugins/qwen4_exp/kernels/qsa_attn_d_kload.metal");

/// Shared: scores and the ragged-tile mask.
const QSA_ATTN_SCORES = kernelSource("plugins/qwen4_exp/kernels/qsa_attn_scores.metal");

/// Quantized variant: V tile, unpacked in-kernel.
const QSA_ATTN_Q_VLOAD = kernelSource("plugins/qwen4_exp/kernels/qsa_attn_q_vload.metal");

/// Dense variant: V tile, read straight from the bf16 cache.
const QSA_ATTN_D_VLOAD = kernelSource("plugins/qwen4_exp/kernels/qsa_attn_d_vload.metal");

/// Shared: online softmax, P@V, and the partials for the merge.
const QSA_ATTN_TILE_CLOSE = kernelSource("plugins/qwen4_exp/kernels/qsa_attn_tile_close.metal");

pub const QSA_ATTN_Q_SOURCE = QSA_ATTN_CONSTS ++ QSA_ATTN_Q_CONSTS ++ QSA_ATTN_ROW_GRID ++ QSA_ATTN_Q_STRIDES ++ QSA_ATTN_ROW ++
    QSA_ATTN_Q_BASES ++ QSA_ATTN_TILE_OPEN ++ QSA_ATTN_Q_KLOAD ++ QSA_ATTN_SCORES ++ QSA_ATTN_Q_VLOAD ++ QSA_ATTN_TILE_CLOSE;

/// The dense (bf16 KV) variant: the same split pass with plain device loads, so a dense
/// cache keeps the verify kernel's split-K grid (never `gatherQsa256`'s prefill grid).
pub const QSA_ATTN_D_SOURCE = QSA_ATTN_CONSTS ++ QSA_ATTN_ROW_GRID ++ QSA_ATTN_D_STRIDES ++ QSA_ATTN_ROW ++
    QSA_ATTN_D_BASES ++ QSA_ATTN_TILE_OPEN ++ QSA_ATTN_D_KLOAD ++ QSA_ATTN_SCORES ++ QSA_ATTN_D_VLOAD ++ QSA_ATTN_TILE_CLOSE;

/// Dense two-segment variant: shared read-only prefix `(pk, pv)` + private tail `(kq, vq)`.
const QSA_ATTN_D2SEG_GRID = kernelSource("plugins/qwen4_exp/kernels/qsa_attn_d2seg_grid.metal");

pub const QSA_ATTN_D_2SEG_SOURCE = QSA_ATTN_CONSTS ++ QSA_ATTN_D2SEG_GRID ++ QSA_ATTN_D_STRIDES ++ QSA_ATTN_ROW ++
    QSA_ATTN_D_BASES ++ QSA_ATTN_TILE_OPEN ++ QSA_ATTN_D_KLOAD ++ QSA_ATTN_SCORES ++ QSA_ATTN_D_VLOAD ++ QSA_ATTN_TILE_CLOSE;

/// The slot-batched quantized split pass: slot `bb` on grid z, `meta` = {Hq, Hk, KB, qL, then kv length and
/// parent capacity per slot}.
const QSA_ATTN_SLOTS_GRID = kernelSource("plugins/qwen4_exp/kernels/qsa_attn_slots_grid.metal");

pub const QSA_ATTN_SLOTS_SOURCE = QSA_ATTN_CONSTS ++ QSA_ATTN_Q_CONSTS ++ QSA_ATTN_SLOTS_GRID ++ QSA_ATTN_ROW ++ QSA_ATTN_Q_BASES ++
    QSA_ATTN_TILE_OPEN ++ QSA_ATTN_Q_KLOAD ++ QSA_ATTN_SCORES ++ QSA_ATTN_Q_VLOAD ++ QSA_ATTN_TILE_CLOSE;

/// The slot-batched dense (bf16 KV) split pass: 2..12 slots share one launch (24 KV buffers +
/// q/scl/blocks/meta = 28 inputs, identical buffer ceiling to the 4-slot quantized kernel).
const QSA_ATTN_DSLOTS_GRID = kernelSource("plugins/qwen4_exp/kernels/qsa_attn_dslots_grid.metal");

pub const QSA_ATTN_DSLOTS_MAX: usize = 12;

pub const QSA_ATTN_DSLOTS_SOURCE = QSA_ATTN_CONSTS ++ QSA_ATTN_DSLOTS_GRID ++ QSA_ATTN_ROW ++ QSA_ATTN_D_BASES ++
    QSA_ATTN_TILE_OPEN ++ QSA_ATTN_D_KLOAD ++ QSA_ATTN_SCORES ++ QSA_ATTN_D_VLOAD ++ QSA_ATTN_TILE_CLOSE;

/// Symmetric INT8 (gs=16, fp16 scales, zero bias) split-K fragments: 4 buffers per slot
/// (kq, ksc, vq, vsc), fitting 6 slots cleanly within Metal's 31-buffer cap (3 + 24 + 1 = 28 inputs).
const QSA_ATTN_SYM8_STRIDES = kernelSource("plugins/qwen4_exp/kernels/qsa_attn_sym8_strides.metal");
const QSA_ATTN_SYM8_BASES = kernelSource("plugins/qwen4_exp/kernels/qsa_attn_sym8_bases.metal");
const QSA_ATTN_SYM8_KLOAD = kernelSource("plugins/qwen4_exp/kernels/qsa_attn_sym8_kload.metal");
const QSA_ATTN_SYM8_VLOAD = kernelSource("plugins/qwen4_exp/kernels/qsa_attn_sym8_vload.metal");
const QSA_ATTN_SYM8_SLOTS_GRID = kernelSource("plugins/qwen4_exp/kernels/qsa_attn_sym8_slots_grid.metal");

pub const QSA_ATTN_SYM8_SLOTS_MAX: usize = 6;

pub const QSA_ATTN_SYM8_SOURCE = QSA_ATTN_CONSTS ++ QSA_ATTN_ROW_GRID ++ QSA_ATTN_SYM8_STRIDES ++ QSA_ATTN_ROW ++
    QSA_ATTN_SYM8_BASES ++ QSA_ATTN_TILE_OPEN ++ QSA_ATTN_SYM8_KLOAD ++ QSA_ATTN_SCORES ++ QSA_ATTN_SYM8_VLOAD ++ QSA_ATTN_TILE_CLOSE;

pub const QSA_ATTN_SYM8_SLOTS_SOURCE = QSA_ATTN_CONSTS ++ QSA_ATTN_SYM8_SLOTS_GRID ++ QSA_ATTN_ROW ++
    QSA_ATTN_SYM8_BASES ++ QSA_ATTN_TILE_OPEN ++ QSA_ATTN_SYM8_KLOAD ++ QSA_ATTN_SCORES ++ QSA_ATTN_SYM8_VLOAD ++ QSA_ATTN_TILE_CLOSE;

/// Direct solo S=1 QSA split-K decode over sym8gs16 KV (reusing `qsa_decode.MERGE_SOURCE`).
pub const QSA_DECODE_SYM8_HEADER = kernelSource("plugins/qwen4_exp/kernels/qsa_decode_sym8_header.metal");
pub const QSA_DECODE_SYM8_PARTS_SOURCE = kernelSource("plugins/qwen4_exp/kernels/qsa_decode_parts_sym8.metal");
pub const QSA_DECODE_SYM8_CH: c_int = 32;

/// msv_attn_qsa256_qmerge: the split-K reduction, one threadgroup per (q head, query row).
/// Standard flash-decoding merge in the log2 domain; `l_j == 0` marks an empty split and is
/// skipped. NSPLIT and qL ride `pacc_shape`, so the config depends on nothing per token.
pub const QSA_ATTN_MERGE_SOURCE = kernelSource("plugins/qwen4_exp/kernels/qsa_attn_merge.metal");

/// Measured split count (M5 Max, qwen4_exp, kv 62k, 8-bit KV, 12 counterbalanced boots):
/// every count 8..64 beats the union gather by 5-13%, only S=6's 16-vs-32 clears the noise
/// floor, so one flat constant. The un-split kernel (12 threadgroups at S=6) ran +15.6%.
pub const QSA_ATTN_NSPLIT_DEFAULT: c_int = 16;

/// Ceiling on the split count; past it the f32 partial buffer costs more traffic than it buys.
pub const QSA_ATTN_MAX_NSPLIT: c_int = 64;

/// Default lower width bound for the fused kernel.
pub const QSA_ATTN_MIN_S_DEFAULT: c_int = 2;

/// Width floor for a batched decode step of two or more slots: its S=1 rows take the fused kernel,
/// which beats the per-slot decode gather there (a lone stream keeps the decode gather).
pub const QSA_ATTN_BATCHED_MIN_S_DEFAULT: c_int = 1;

pub var qsa_attn_nsplit_override: ?c_int = null;
pub var qsa_attn_min_s_override: ?c_int = null;

/// Splits per (row, kv head): a measured constant, independent of kv and the row's key
/// count (NSPLIT is a template).
pub fn qsaAttnNSplit() c_int {
    const forced = qsa_attn_nsplit_override orelse 0;
    if (forced > 0) {
        var f: c_int = 1;
        while (f < forced and f < QSA_ATTN_MAX_NSPLIT) f *= 2;
        return f;
    }
    return QSA_ATTN_NSPLIT_DEFAULT;
}

/// Lowest query width the fused kernel serves.
pub fn qsaAttnMinS() c_int {
    const v = qsa_attn_min_s_override orelse QSA_ATTN_MIN_S_DEFAULT;
    return @max(1, @min(v, FUSED256_MIN_Q_LEN - 1));
}

/// Lowest width the fused kernel serves for S=1 rows of a batched step with two or more slots.
pub fn qsaAttnBatchedMinS() c_int {
    return @max(1, @min(QSA_ATTN_BATCHED_MIN_S_DEFAULT, FUSED256_MIN_Q_LEN - 1));
}

/// Does the fused sparse-attention kernel serve this call? Dense KV takes the kernel's bf16
/// variant (same split-K grid). It must never fall into `gatherQsa256`, the prefill kernel,
/// whose grid starves at a verify width (16k fp16: 77.7 vs 93.6 tok/s).
pub fn qsaSparseAttnServes(has_quant_triple: bool, seq_len: c_int, min_s: c_int) bool {
    if (seq_len < min_s or seq_len >= FUSED256_MIN_Q_LEN) return false;
    return has_quant_triple or qsaAttnDenseEnabled();
}

/// Will the fused verify kernel take a verify-width (2..15) call on this KV type? Its switch,
/// its width floor and its dense switch; no kv floor, because it reads each row's own
/// O(budget) keys at any kv.
pub fn qsaFusedVerifyServes(quantized: bool, seq_len: c_int) bool {
    if (seq_len < 2 or seq_len >= FUSED256_MIN_Q_LEN) return false;
    return qsaAttnKernelEnabled() and qsaSparseAttnServes(quantized, seq_len, qsaAttnMinS());
}

/// The indexer's choice for one single-slot call: per-row block selection (`true`) or the
/// dense `[S, kv]` mask. Prefill and decode widths gather past `qsaGatherMinKv`. Verify widths
/// take blocks wherever the fused kernel serves them (every kv the indexer is active);
/// otherwise only past the union gather's own floor.
pub fn qsaWantsBlocks(batch: c_int, kv: c_int, seq_len: c_int, quantized: bool) bool {
    if (batch != 1 or !qsaGatherEnabled()) return false;
    if (qsaFusedVerifyServes(quantized, seq_len)) return true;
    if (seq_len >= FUSED256_MIN_Q_LEN) return kv > qsaPrefillGatherMinKv();
    if (kv <= qsaGatherMinKv()) return false;
    if (seq_len == 1) return qsaDecodeGatherEnabled();
    return qsaVerifyGatherEnabled() and kv > qsaVerifyGatherMinKvFor(quantized);
}

var qsa_attn_merge_kernel_cached: ?mlx.mlx_fast_metal_kernel = null;

fn getQsaAttnMergeKernel() !mlx.mlx_fast_metal_kernel {
    if (qsa_attn_merge_kernel_cached) |kk| return kk;
    const input_names = [_][*:0]const u8{ "pacc", "pml" };
    const output_names = [_][*:0]const u8{"out"};
    const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new(
        "msv_attn_qsa256_qmerge",
        in_vec,
        out_vec,
        QSA_ATTN_MERGE_SOURCE,
        ATTN_QSA256_KERNEL_HEADER,
        false,
        false,
    );
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    qsa_attn_merge_kernel_cached = kernel;
    return kernel;
}

/// Threadgroup tile depth: 16 keys stages 12 KiB, half the dense prefill kernel's footprint.
pub const QSA_ATTN_BK: c_int = 16;

pub var qsa_attn_bk_override: ?c_int = null;

/// Threadgroup tile depth (`QSA_ATTN_BK`; the test seam must be a multiple of 8, `KT = BK / 8`). A new value owes a
/// re-run of the NSPLIT sweep.
pub fn qsaAttnBk() c_int {
    const v = qsa_attn_bk_override orelse QSA_ATTN_BK;
    if (v <= 0 or @rem(v, 8) != 0 or v > 32) return QSA_ATTN_BK;
    return v;
}


var qsa_attn_q_kernel_cached: ?mlx.mlx_fast_metal_kernel = null;
var qsa_attn_sym8_kernel_cached: ?mlx.mlx_fast_metal_kernel = null;
var qsa_attn_d_kernel_cached: ?mlx.mlx_fast_metal_kernel = null;
var qsa_attn_d_2seg_kernel_cached: ?mlx.mlx_fast_metal_kernel = null;
var qsa_nax_split_kernel_cached: ?mlx.mlx_fast_metal_kernel = null;
var qsa_nax_split_2seg_kernel_cached: ?mlx.mlx_fast_metal_kernel = null;
var qsa_decode_sym8_parts_kernel_cached: ?mlx.mlx_fast_metal_kernel = null;
var qsa_decode_sym8_merge_kernel_cached: ?mlx.mlx_fast_metal_kernel = null;

pub const QSA_NAX_SPLIT_HEADER = "#define QSA_NAX_SPLIT 1\n" ++ qsa_gather.QSA_NAX_HEADER;
pub const QSA_NAX_SPLIT_2SEG_HEADER = "#define QSA_TWO_SEG 1\n" ++ QSA_NAX_SPLIT_HEADER;

/// Split-K count for `msv_qsa_nax_split`: 32 splits at narrow verify widths (1..4 rows) to saturate GPU cores,
/// 16 splits from 5 rows up where query rows already fill the grid.
pub fn qsaNaxSplitNSplit(seq_len: c_int) c_int {
    return if (seq_len <= 4) 32 else 16;
}

/// Threadgroup bytes for `msv_qsa_nax_split` (PAIR=0: only `xchg[2][8*32]` + minimal 1-elem placeholders).
pub const qsa_nax_split_tg_bytes: usize = 2 * 8 * 32 * 4 + 4 + 2 + 2 * 4;

fn getQsaNaxSplitKernel(two_seg: bool) !mlx.mlx_fast_metal_kernel {
    const cached = if (two_seg) &qsa_nax_split_2seg_kernel_cached else &qsa_nax_split_kernel_cached;
    if (cached.*) |kk| return kk;
    const input_names: []const [*:0]const u8 = if (two_seg) &.{ "q", "pk", "pv", "k", "v", "scl", "blocks" } else &.{ "q", "k", "v", "scl", "blocks" };
    const output_names = [_][*:0]const u8{ "pacc", "pml" };
    const in_vec = mlx.mlx_vector_string_new_data(input_names.ptr, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new(
        if (two_seg) "msv_qsa_nax_split_2seg" else "msv_qsa_nax_split",
        in_vec,
        out_vec,
        qsa_gather.QSA_NAX_SOURCE,
        if (two_seg) QSA_NAX_SPLIT_2SEG_HEADER else QSA_NAX_SPLIT_HEADER,
        false, // K/V are cache views
        false,
    );
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    cached.* = kernel;
    return kernel;
}

fn getQsaAttnDKernel(two_seg: bool) !mlx.mlx_fast_metal_kernel {
    const cached = if (two_seg) &qsa_attn_d_2seg_kernel_cached else &qsa_attn_d_kernel_cached;
    if (cached.*) |kk| return kk;
    const input_names: []const [*:0]const u8 = if (two_seg) &.{ "q", "scl", "blocks", "kq", "vq", "pk", "pv" } else &.{ "q", "scl", "blocks", "kq", "vq" };
    const output_names = [_][*:0]const u8{ "pacc", "pml" };
    const in_vec = mlx.mlx_vector_string_new_data(input_names.ptr, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new(
        if (two_seg) "msv_attn_qsa256_dsplit_2seg" else "msv_attn_qsa256_dsplit",
        in_vec,
        out_vec,
        if (two_seg) QSA_ATTN_D_2SEG_SOURCE else QSA_ATTN_D_SOURCE,
        if (two_seg) qsa_gather.ATTN_QSA256_2SEG_HEADER else ATTN_QSA256_KERNEL_HEADER,
        false, // K/V are cache views
        false,
    );
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    cached.* = kernel;
    return kernel;
}

fn getQsaAttnQKernel() !mlx.mlx_fast_metal_kernel {
    if (qsa_attn_q_kernel_cached) |kk| return kk;
    const input_names = [_][*:0]const u8{ "q", "scl", "blocks", "kq", "ksc", "kbi", "vq", "vsc", "vbi" };
    const output_names = [_][*:0]const u8{ "pacc", "pml" };
    const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new(
        "msv_attn_qsa256_qsplit",
        in_vec,
        out_vec,
        QSA_ATTN_Q_SOURCE,
        ATTN_QSA256_KERNEL_HEADER,
        false, // packed triples are cache VIEWS — a contiguous copy erases the win
        false,
    );
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    qsa_attn_q_kernel_cached = kernel;
    return kernel;
}

var qsa_attn_slots_kernel_cached: ?mlx.mlx_fast_metal_kernel = null;
var qsa_attn_sym8_slots_kernel_cached: ?mlx.mlx_fast_metal_kernel = null;
var qsa_attn_dslots_kernel_cached: ?mlx.mlx_fast_metal_kernel = null;

fn getQsaAttnSym8Kernel() !mlx.mlx_fast_metal_kernel {
    if (qsa_attn_sym8_kernel_cached) |kk| return kk;
    const input_names = [_][*:0]const u8{ "q", "scl", "blocks", "kq", "ksc", "vq", "vsc" };
    const output_names = [_][*:0]const u8{ "pacc", "pml" };
    const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new(
        "msv_attn_qsa256_sym8_split",
        in_vec,
        out_vec,
        QSA_ATTN_SYM8_SOURCE,
        ATTN_QSA256_KERNEL_HEADER,
        false,
        false,
    );
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    qsa_attn_sym8_kernel_cached = kernel;
    return kernel;
}

/// One pipeline for 2..6 sym8gs16 slots: each slot's four arrays bind slot-major after q/scl/blocks,
/// `meta` last; an absent slot repeats slot 0's.
fn getQsaAttnSym8SlotsKernel() !mlx.mlx_fast_metal_kernel {
    if (qsa_attn_sym8_slots_kernel_cached) |kk| return kk;
    const input_names = comptime blk: {
        var nm: [28][*:0]const u8 = undefined;
        nm[0..3].* = .{ "q", "scl", "blocks" };
        for (0..QSA_ATTN_SYM8_SLOTS_MAX * 4) |i| nm[3 + i] = std.fmt.comptimePrint("{s}{d}", .{ ([_][]const u8{ "kq", "ksc", "vq", "vsc" })[i % 4], i / 4 });
        nm[27] = "meta";
        break :blk nm;
    };
    const output_names = [_][*:0]const u8{ "pacc", "pml" };
    const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new("msv_attn_qsa256_sym8_slots", in_vec, out_vec, QSA_ATTN_SYM8_SLOTS_SOURCE, ATTN_QSA256_KERNEL_HEADER, false, false);
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    qsa_attn_sym8_slots_kernel_cached = kernel;
    return kernel;
}

const QsaDecSym8CfgKey = struct { hq: c_int, hk: c_int, kb: c_int, ratio: c_int, ns: c_int, placed: c_int };
var qsa_dec_sym8_cfgs = QsaCfgCache(QsaDecSym8CfgKey, 2){};

fn getQsaDecodeSym8PartsKernel() !mlx.mlx_fast_metal_kernel {
    if (qsa_decode_sym8_parts_kernel_cached) |kk| return kk;
    const ins = [_][*:0]const u8{ "q", "scl", "blocks", "kq", "ksc", "vq", "vsc", "place" };
    const outs = [_][*:0]const u8{ "pacc", "pml" };
    const in_vec = mlx.mlx_vector_string_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const k = mlx.mlx_fast_metal_kernel_new("msv_qsa_dec_parts_sym8", in_vec, out_vec, QSA_DECODE_SYM8_PARTS_SOURCE, QSA_DECODE_SYM8_HEADER, false, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    qsa_decode_sym8_parts_kernel_cached = k;
    return k;
}

fn getQsaDecodeSym8MergeKernel() !mlx.mlx_fast_metal_kernel {
    if (qsa_decode_sym8_merge_kernel_cached) |kk| return kk;
    const ins = [_][*:0]const u8{ "pacc", "pml" };
    const outs = [_][*:0]const u8{"out"};
    const in_vec = mlx.mlx_vector_string_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const k = mlx.mlx_fast_metal_kernel_new("msv_qsa_dec_merge_sym8", in_vec, out_vec, qsa_decode.MERGE_SOURCE, QSA_DECODE_SYM8_HEADER, false, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    qsa_decode_sym8_merge_kernel_cached = k;
    return k;
}

/// Direct solo `S=1` QSA decode over `sym_i8` gs=16 KV (`D=256`), with optional MTP head placement.
pub fn qsaDecodeSym8(
    s: mlx.mlx_stream,
    q: mlx.mlx_array,
    kv_view: *const DenseKVView,
    blocks: mlx.mlx_array,
    ratio: c_int,
    attn_scale: f32,
    live_end_opt: ?mlx.mlx_array,
    dead_end: c_int,
    max_dead: c_int,
) !?mlx.mlx_array {
    if (!qsaAttnKernelEnabled() or !mlx.streamIsGpu(s)) return null;
    if (q.ctx == null or blocks.ctx == null) return null;
    if (!kv_view.isSym8() or kv_view.bits != 8 or kv_view.group_size != 16) return null;
    if (mlx.mlx_array_ndim(q) != 4 or mlx.mlx_array_ndim(blocks) != 3) return null;
    if (mlx.mlx_array_dtype(q) != .bfloat16 or mlx.mlx_array_dtype(blocks) != .int32) return null;
    const kvin = qsaAttnSym8Inputs(kv_view) orelse return null;
    const qs = mlx.getShape(q);
    const bs = mlx.getShape(blocks);
    if (qs[0] != 1 or qs[2] != 1 or qs[3] != 256 or bs[0] != 1 or bs[1] != 1) return null;
    const hq = qs[1];
    const hk = kvin.h_kv;
    const total_kv = kvin.kv;
    if (hk <= 0 or ratio <= 0 or bs[2] < 8 or @rem(hq, hk) != 0 or @divTrunc(hq, hk) > 32 or @rem(QSA_DECODE_SYM8_CH, ratio) != 0) return null;
    const gqa = @divExact(hq, hk);

    var place_arr: mlx.mlx_array = undefined;
    const placed: c_int = if (live_end_opt != null) 1 else 0;
    var ns: c_int = @divTrunc(bs[2] * ratio + ratio - 1 + QSA_DECODE_SYM8_CH - 1, QSA_DECODE_SYM8_CH);
    if (live_end_opt) |le| {
        if (le.ctx == null or max_dead < 0) return null;
        if (dead_end <= 0 or dead_end > total_kv) return null;
        if (total_kv - dead_end > qsa_decode.MAX_PLACED_PAST_DEAD) return null;
        ns = qsa_decode.placedSplits(bs[2], ratio, max_dead);
        var le1 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(le1);
        try mlx.check(mlx.mlx_reshape(&le1, le, &[_]c_int{1}, 1, s));
        var le_i32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(le_i32);
        try mlx.check(mlx.mlx_astype(&le_i32, le1, .int32, s));
        const de_data = [_]i32{@intCast(dead_end)};
        const de1 = mlx.mlx_array_new_data(&de_data, &[_]c_int{1}, 1, .int32);
        defer _ = mlx.mlx_array_free(de1);
        const parts_p = [_]mlx.mlx_array{ le_i32, de1 };
        const pvec = mlx.mlx_vector_array_new_data(&parts_p, 2);
        defer _ = mlx.mlx_vector_array_free(pvec);
        place_arr = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_concatenate_axis(&place_arr, pvec, 0, s));
    } else {
        const z = [_]i32{ 0, 0 };
        place_arr = mlx.mlx_array_new_data(&z, &[_]c_int{2}, 1, .int32);
    }
    defer _ = mlx.mlx_array_free(place_arr);

    var q_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_c);
    try mlx.check(mlx.mlx_contiguous(&q_c, q, false, s));
    var b_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b_c);
    try mlx.check(mlx.mlx_contiguous(&b_c, blocks, false, s));

    const pk_kern = getQsaDecodeSym8PartsKernel() catch return null;
    const mk_kern = getQsaDecodeSym8MergeKernel() catch return null;
    const key = QsaDecSym8CfgKey{ .hq = hq, .hk = hk, .kb = bs[2], .ratio = ratio, .ns = ns, .placed = placed };
    const cfgs = qsa_dec_sym8_cfgs.get(key) orelse blk: {
        const parts = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(parts);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(parts, &[_]c_int{ hq, ns, 256 }, 3, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(parts, &[_]c_int{ hq, ns, 2 }, 3, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(parts, ns * gqa * 32, hk, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(parts, gqa * 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(parts, "T", .bfloat16));
        inline for (.{ .{ "GQA", gqa }, .{ "KB", bs[2] }, .{ "RATIO", ratio }, .{ "CH", QSA_DECODE_SYM8_CH }, .{ "NS", ns }, .{ "PLACED", placed } }) |kv_arg| {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(parts, kv_arg[0], kv_arg[1]));
        }
        const merge = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(merge);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(merge, &[_]c_int{ 1, hq, 1, 256 }, 4, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(merge, 256 * hq, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(merge, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(merge, "T", .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(merge, "NS", ns));
        qsa_dec_sym8_cfgs.put(key, .{ parts, merge });
        break :blk .{ parts, merge };
    };

    const scl_data = [_]f32{attn_scale};
    const scl = mlx.mlx_array_new_data(&scl_data, &[_]c_int{1}, 1, .float32);
    defer _ = mlx.mlx_array_free(scl);
    const ins = [_]mlx.mlx_array{ q_c, scl, b_c, kvin.arrays[0], kvin.arrays[1], kvin.arrays[2], kvin.arrays[3], place_arr };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var parts_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(parts_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&parts_vec, pk_kern, in_vec, cfgs[0], s));
    if (mlx.mlx_vector_array_size(parts_vec) != 2) return error.MetalKernelBadOutputCount;
    var pacc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pacc);
    var pml = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pml);
    try mlx.check(mlx.mlx_vector_array_get(&pacc, parts_vec, 0));
    try mlx.check(mlx.mlx_vector_array_get(&pml, parts_vec, 1));

    const merge_in = [_]mlx.mlx_array{ pacc, pml };
    const merge_vec = mlx.mlx_vector_array_new_data(&merge_in, merge_in.len);
    defer _ = mlx.mlx_vector_array_free(merge_vec);
    var outs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs_vec, mk_kern, merge_vec, cfgs[1], s));
    if (mlx.mlx_vector_array_size(outs_vec) != 1) return error.MetalKernelBadOutputCount;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, outs_vec, 0));
    return out;
}

/// One pipeline for 2..4 slots: each slot's six triples bind slot-major after q/scl/blocks (so one slot's inputs
/// lay out as the solo kernel's), `meta` last; an absent slot repeats slot 0's.
fn getQsaAttnSlotsKernel() !mlx.mlx_fast_metal_kernel {
    if (qsa_attn_slots_kernel_cached) |kk| return kk;
    const input_names = comptime blk: {
        var nm: [28][*:0]const u8 = undefined;
        nm[0..3].* = .{ "q", "scl", "blocks" };
        for (0..24) |i| nm[3 + i] = std.fmt.comptimePrint("{s}{d}", .{ ([_][]const u8{ "kq", "ksc", "kbi", "vq", "vsc", "vbi" })[i % 6], i / 6 });
        nm[27] = "meta";
        break :blk nm;
    };
    const output_names = [_][*:0]const u8{ "pacc", "pml" };
    const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new("msv_attn_qsa256_qsplit_slots", in_vec, out_vec, QSA_ATTN_SLOTS_SOURCE, ATTN_QSA256_KERNEL_HEADER, false, false);
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    qsa_attn_slots_kernel_cached = kernel;
    return kernel;
}

/// One pipeline for 2..12 dense bf16 slots: each slot's (kq, vq) pair binds slot-major after q/scl/blocks,
/// `meta` last; absent slots repeat slot 0's handles.
fn getQsaAttnDenseSlotsKernel() !mlx.mlx_fast_metal_kernel {
    if (qsa_attn_dslots_kernel_cached) |kk| return kk;
    const input_names = comptime blk: {
        var nm: [28][*:0]const u8 = undefined;
        nm[0..3].* = .{ "q", "scl", "blocks" };
        for (0..QSA_ATTN_DSLOTS_MAX) |i| {
            nm[3 + 2 * i] = std.fmt.comptimePrint("kq{d}", .{i});
            nm[3 + 2 * i + 1] = std.fmt.comptimePrint("vq{d}", .{i});
        }
        nm[27] = "meta";
        break :blk nm;
    };
    const output_names = [_][*:0]const u8{ "pacc", "pml" };
    const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new("msv_attn_qsa256_dsplit_slots", in_vec, out_vec, QSA_ATTN_DSLOTS_SOURCE, ATTN_QSA256_KERNEL_HEADER, false, false);
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    qsa_attn_dslots_kernel_cached = kernel;
    return kernel;
}


/// Fused QSA sparse attention at verify widths and batched decode; the test seam's false runs the gather arms.
pub fn qsaAttnKernelEnabled() bool {
    return transformer.qsa_attn_kernel_override orelse true;
}

pub var qsa_attn_dense_override: ?bool = null;

/// The fused kernel's bf16 (dense KV) variant; the test seam's false hands dense KV back to the mask arm and the
/// union gather.
pub fn qsaAttnDenseEnabled() bool {
    return qsa_attn_dense_override orelse true;
}

const QsaAttnCfgKey = struct {
    /// Its batch axis is the slot count.
    q_shape: ShapeKey,
    /// Shapes the grid and is not recoverable from the q shape.
    h_kv: c_int,
    bits: u8,
    gs: u32,
    sym_i8: bool = false,
    nsg: c_int,
    nsplit: c_int,
    bk: c_int,
    ratio: c_int,
    nax: bool,
    dtype: mlx.mlx_dtype,
};
var qsa_attn_cfgs = QsaCfgCache(QsaAttnCfgKey, 2){};

var qsa_attn_engaged_bits: OneShotBits = .{};

/// The K/V inputs one variant of the split pass reads, validated. `bits == 16` is the dense
/// (bf16) variant; its two arrays bind to `kq`/`vq`.
const QsaAttnKvInputs = struct {
    arrays: [6]mlx.mlx_array,
    n: usize,
    h_kv: c_int,
    kv: c_int,
    bits: u8,
    gs: u32,
    sym_i8: bool = false,
};

/// The 4-buffer sym_i8 gs=16 inputs, or null when the sym_i8 variant cannot read them.
fn qsaAttnSym8Inputs(kv_view: *const DenseKVView) ?QsaAttnKvInputs {
    if (!kv_view.isSym8() or kv_view.bits != 8 or kv_view.group_size != 16) return null;
    const arrays = [6]mlx.mlx_array{
        kv_view.k_triple_q, kv_view.k_triple_scales, kv_view.v_triple_q, kv_view.v_triple_scales,
        .{ .ctx = null },   .{ .ctx = null },
    };
    for (arrays[0..4]) |a| {
        if (a.ctx == null or mlx.mlx_array_ndim(a) != 4) return null;
    }
    if (mlx.mlx_array_dtype(arrays[0]) != .uint32 or mlx.mlx_array_dtype(arrays[2]) != .uint32) return null;
    if (mlx.mlx_array_dtype(arrays[1]) != .float16 or mlx.mlx_array_dtype(arrays[3]) != .float16) return null;
    const ks = mlx.getShape(arrays[0]);
    const vs = mlx.getShape(arrays[2]);
    if (ks.len != 4 or vs.len != 4 or ks[0] != 1 or vs[0] != 1) return null;
    if (ks[3] != 64 or vs[3] != 64) return null;
    const h_kv = ks[1];
    const kv = ks[2];
    if (vs[1] != h_kv or vs[2] != kv) return null;
    const ksc_sh = mlx.getShape(arrays[1]);
    const vsc_sh = mlx.getShape(arrays[3]);
    if (ksc_sh.len != 4 or vsc_sh.len != 4 or ksc_sh[0] != 1 or vsc_sh[0] != 1) return null;
    if (ksc_sh[1] != h_kv or vsc_sh[1] != h_kv or ksc_sh[2] != kv or vsc_sh[2] != kv or ksc_sh[3] != 16 or vsc_sh[3] != 16) return null;
    for (arrays[0..4]) |a| {
        if (mlx.arrayStridesIfAvailable(a)) |st| {
            if (st[3] != 1) return null;
        }
    }
    return .{ .arrays = arrays, .n = 4, .h_kv = h_kv, .kv = kv, .bits = 8, .gs = 16, .sym_i8 = true };
}

/// The packed affine triples, or null when the quantized variant cannot read them.
fn qsaAttnQuantInputs(kv_view: *const DenseKVView) ?QsaAttnKvInputs {
    if (kv_view.bits != 4 and kv_view.bits != 8) return null;
    if (kv_view.group_size == 0 or @rem(@as(c_int, 256), @as(c_int, @intCast(kv_view.group_size))) != 0) return null;
    // One quant group per 8-dim staging chunk.
    if (kv_view.group_size % 8 != 0) return null;
    // `has_quant_triple` promises all six handles; a null ctx would fault, so check.
    const arrays = [6]mlx.mlx_array{
        kv_view.k_triple_q, kv_view.k_triple_scales, kv_view.k_triple_biases,
        kv_view.v_triple_q, kv_view.v_triple_scales, kv_view.v_triple_biases,
    };
    for (arrays) |a| {
        if (a.ctx == null) return null;
    }
    if (mlx.mlx_array_ndim(kv_view.k_triple_q) != 4 or mlx.mlx_array_ndim(kv_view.v_triple_q) != 4) return null;
    const ks = mlx.getShape(kv_view.k_triple_q);
    const vs = mlx.getShape(kv_view.v_triple_q);
    const vpw: c_int = @divExact(@as(c_int, 32), @as(c_int, kv_view.bits));
    if (ks.len != 4 or vs.len != 4 or ks[0] != 1 or vs[0] != 1) return null;
    if (ks[3] * vpw != 256 or vs[3] * vpw != 256) return null;
    const h_kv = ks[1];
    const kv = ks[2];
    if (vs[1] != h_kv or vs[2] != kv) return null;
    const groups: c_int = @divExact(@as(c_int, 256), @as(c_int, @intCast(kv_view.group_size)));
    const ksc_sh = mlx.getShape(kv_view.k_triple_scales);
    const vsc_sh = mlx.getShape(kv_view.v_triple_scales);
    if (ksc_sh.len != 4 or vsc_sh.len != 4 or ksc_sh[3] != groups or vsc_sh[3] != groups) return null;
    if (ksc_sh[2] != kv or vsc_sh[2] != kv) return null;
    // `ensure_row_contiguous = false` (the packed triples are cache views), so the kernel
    // indexes every innermost axis with unit stride; decline evaluated inputs that are not.
    for (arrays) |a| {
        if (mlx.arrayStridesIfAvailable(a)) |st| {
            if (st[3] != 1) return null;
        }
    }
    return .{ .arrays = arrays, .n = 6, .h_kv = h_kv, .kv = kv, .bits = kv_view.bits, .gs = kv_view.group_size };
}

/// The bf16 K/V views, or null when the dense variant cannot read them. Layout is the
/// kernel's business: a lazy view reports row-contiguous strides until it is evaluated and
/// mlx-c exposes no data offset, so the host cannot judge alignment. The kernel checks the
/// bound pointer and the real strides and falls back to element loads (`k_vec`/`v_vec`).
fn qsaAttnDenseInputs(kv_view: *const DenseKVView) ?QsaAttnKvInputs {
    if (kv_view.has_split_prefix) {
        const pk = kv_view.prefix_k;
        const pv = kv_view.prefix_v;
        const tk = kv_view.tail_k;
        const tv = kv_view.tail_v;
        if (pk.ctx == null or pv.ctx == null or tk.ctx == null or tv.ctx == null) return null;
        if (mlx.mlx_array_ndim(pk) != 4 or mlx.mlx_array_ndim(pv) != 4 or mlx.mlx_array_ndim(tk) != 4 or mlx.mlx_array_ndim(tv) != 4) return null;
        if (mlx.mlx_array_dtype(pk) != .bfloat16 or mlx.mlx_array_dtype(pv) != .bfloat16 or mlx.mlx_array_dtype(tk) != .bfloat16 or mlx.mlx_array_dtype(tv) != .bfloat16) return null;
        const pks = mlx.getShape(pk);
        const tks = mlx.getShape(tk);
        if (!std.mem.eql(c_int, pks, mlx.getShape(pv)) or !std.mem.eql(c_int, tks, mlx.getShape(tv))) return null;
        if (pks[0] != 1 or tks[0] != 1 or pks[1] != tks[1] or pks[2] <= 0 or tks[2] <= 0 or pks[3] != 256 or tks[3] != 256) return null;
        var arrays: [6]mlx.mlx_array = @splat(.{ .ctx = null });
        arrays[0] = tk;
        arrays[1] = tv;
        arrays[2] = pk;
        arrays[3] = pv;
        return .{ .arrays = arrays, .n = 4, .h_kv = pks[1], .kv = pks[2] + tks[2], .bits = 16, .gs = 0 };
    }
    const k = kv_view.k;
    const v = kv_view.v;
    if (k.ctx == null or v.ctx == null) return null;
    if (mlx.mlx_array_ndim(k) != 4 or mlx.mlx_array_ndim(v) != 4) return null;
    if (mlx.mlx_array_dtype(k) != .bfloat16 or mlx.mlx_array_dtype(v) != .bfloat16) return null;
    const ks = mlx.getShape(k);
    const vs = mlx.getShape(v);
    if (ks[0] != 1 or ks[3] != 256 or !std.mem.eql(c_int, ks, vs)) return null;
    var arrays: [6]mlx.mlx_array = @splat(.{ .ctx = null });
    arrays[0] = k;
    arrays[1] = v;
    return .{ .arrays = arrays, .n = 2, .h_kv = ks[1], .kv = ks[2], .bits = 16, .gs = 0 };
}

/// One fused sparse-attention dispatch for a verify-width block or a batched decode row: each
/// row indexes its own selected blocks plus its own tail. Quantized KV unpacks its triples
/// in-kernel; dense (bf16) KV takes the same split pass with plain loads. Null = declined.
pub fn qsaSparseAttn(
    s: mlx.mlx_stream,
    q_rope: mlx.mlx_array, // [1, Hq, S, 256] bf16, post-RoPE
    kv_view: *const DenseKVView, // cache AFTER this block's append
    blocks: mlx.mlx_array, // [1, S, kb] int32 ascending, INT_MAX padded
    ratio: c_int,
    attn_scale: f32,
) !?mlx.mlx_array {
    return qsaSparseAttnFloor(s, q_rope, kv_view[0..1], &.{blocks}, ratio, attn_scale, qsaAttnMinS());
}

/// `qsaSparseAttn` under an explicit width floor (the batched decode floor for S=1 rows of a batch).
/// One view and block list per q batch row: 2..4 quantized or 2..12 dense (NAX) S=1..15 slots share one
/// launch, exactly as N solo launches.
pub fn qsaSparseAttnFloor(
    s: mlx.mlx_stream,
    q_rope: mlx.mlx_array,
    views: []const DenseKVView,
    blocks: []const mlx.mlx_array,
    ratio: c_int,
    attn_scale: f32,
    min_s: c_int,
) !?mlx.mlx_array {
    if (!qsaAttnKernelEnabled()) return null;
    if (!mlx.streamIsGpu(s)) return null;
    const n = views.len;
    if (n == 0 or blocks.len != n) return null;
    const kv_view = &views[0];
    const is_sym8 = kv_view.isSym8();
    const is_quant = kv_view.isQuant();
    const max_n: usize = if (is_sym8) QSA_ATTN_SYM8_SLOTS_MAX else if (kv_view.has_quant_triple) 4 else QSA_ATTN_DSLOTS_MAX;
    if (n > max_n) return null;
    if (mlx.mlx_array_ndim(q_rope) != 4 or mlx.mlx_array_ndim(blocks[0]) != 3) return null;
    const qs = mlx.getShape(q_rope);
    const seq_len = qs[2];
    // `min_s` keeps a lone decode row on `qsaDecodeGatherAttn` (a batched step lowers it);
    // prefill keeps `gatherQsa256`; a dense cache follows `qsaAttnDenseEnabled`.
    if (!qsaSparseAttnServes(is_quant, seq_len, min_s)) return null;
    if (qs[0] != n or qs[3] != 256 or (n > 1 and (seq_len < 1 or seq_len >= FUSED256_MIN_Q_LEN))) return null;
    if (mlx.mlx_array_dtype(q_rope) != .bfloat16) return null;
    if (mlx.mlx_array_dtype(blocks[0]) != .int32) return null;
    const bs = mlx.getShape(blocks[0]);
    if (bs[0] != 1 or bs[1] != seq_len or bs[2] <= 0) return null;
    // `kb` rides `blocks_shape[2]` (the slot kernel: `meta[2]`) into the kernel.
    _ = bs[2];
    if (ratio <= 0) return null;
    // MLX binds an input under 8 elements in the `constant` address space, and the kernel's
    // `const device int* blk` then fails to compile (a throw at eval, not a decline).
    if (bs[1] * bs[2] < 8) return null;

    const kvin = (if (is_sym8) qsaAttnSym8Inputs(kv_view) else if (kv_view.has_quant_triple) qsaAttnQuantInputs(kv_view) else qsaAttnDenseInputs(kv_view)) orelse return null;
    const dense = kvin.bits == 16;
    const sym_i8 = kvin.sym_i8;
    const two_seg = dense and kvin.n == 4;
    if (n > 1 and two_seg) return null;
    const h_kv = kvin.h_kv;
    const kv = kvin.kv;
    if (h_kv <= 0 or kv < seq_len) return null;
    if (@rem(qs[1], h_kv) != 0) return null;
    // Slots: one geometry and dtype, `device`-bound KV buffers. The kernel cannot bind each slot's strides
    // (past Metal's 31) and a lazy view reports contiguous strides until evaluated, so `meta` carries each
    // slot's parent capacity; each slot's KV buffers are row-contiguous and share it on the kv axis.
    var meta: [4 + 2 * QSA_ATTN_DSLOTS_MAX]i32 = .{ qs[1], h_kv, bs[2], seq_len } ++ @as([2 * QSA_ATTN_DSLOTS_MAX]i32, @splat(0));
    var inputs_arr: [28]mlx.mlx_array = undefined;
    if (n > 1) for (views, blocks, 0..) |*v, blk, i| {
        if (dense and v.has_split_prefix) return null;
        if (v.isSym8() != sym_i8 or v.has_quant_triple != kv_view.has_quant_triple) return null;
        const kin = (if (sym_i8) qsaAttnSym8Inputs(v) else if (dense) qsaAttnDenseInputs(v) else qsaAttnQuantInputs(v)) orelse return null;
        if (blk.ctx == null or mlx.mlx_array_dtype(blk) != .int32 or !std.mem.eql(c_int, mlx.getShape(blk), bs)) return null;
        if (kin.bits != kvin.bits or kin.gs != kvin.gs or kin.h_kv != h_kv or kin.kv < seq_len or v.kv_cap < kin.kv) return null;
        for (kin.arrays[0..kin.n], kvin.arrays[0..kvin.n]) |x, x0| if (mlx.mlx_array_size(x) < 8 or mlx.mlx_array_dtype(x) != mlx.mlx_array_dtype(x0)) return null;
        if (dense) for (kin.arrays[0..2]) |x| {
            if (mlx.arrayStridesIfAvailable(x)) |st| {
                if (st[3] != 1 or st[2] != 256 or (h_kv > 1 and st[1] != @as(usize, @intCast(v.kv_cap)) * 256)) return null;
            }
        };
        meta[4 + 2 * i ..][0..2].* = .{ kin.kv, v.kv_cap };
        if (sym_i8) {
            inputs_arr[3 + 4 * i ..][0..4].* = kin.arrays[0..4].*;
        } else if (dense) {
            inputs_arr[3 + 2 * i ..][0..2].* = kin.arrays[0..2].*;
        } else {
            inputs_arr[3 + 6 * i ..][0..6].* = kin.arrays;
        }
    };
    const gqa = @divExact(qs[1], h_kv);
    if (gqa <= 0 or gqa > 64) return null;

    // On M5+ NAX, dense bf16 verify widths (S = 2..15) run split-K `qsa_nax` (PAIR=0, ~2 KB TG)
    // feeding the existing `qsa_attn_merge` kernel; S = 1 stays on `qsa_decode_parts.metal`.
    const use_nax_split = n == 1 and dense and seq_len >= 2 and seq_len < FUSED256_MIN_Q_LEN and
        ratio == qsa_gather.QSA_NAX_RATIO and bs[2] == qsa_gather.QSA_NAX_TOPK and
        gqa >= qsa_gather.QSA_NAX_GQA_MIN and gqa <= qsa_gather.QSA_NAX_GQA_MAX and
        qsa_attn_bk_override == null and qsa_gather.qsaNaxReady() and
        qsa_gather.qsaNaxAligned(q_rope, kvin.arrays[0], kvin.arrays[1], blocks[0]) and
        (!two_seg or qsa_gather.qsaNaxAligned(q_rope, kvin.arrays[2], kvin.arrays[3], blocks[0]));
    const kernel = (if (use_nax_split) getQsaNaxSplitKernel(two_seg) else if (n > 1) (if (sym_i8) getQsaAttnSym8SlotsKernel() else if (dense) getQsaAttnDenseSlotsKernel() else getQsaAttnSlotsKernel()) else if (sym_i8) getQsaAttnSym8Kernel() else if (dense) getQsaAttnDKernel(two_seg) else getQsaAttnQKernel()) catch return null;
    const merge_kernel = getQsaAttnMergeKernel() catch return null;
    const nsg: c_int = if (use_nax_split) 2 else @divTrunc(gqa + 7, 8);
    const nsplit: c_int = if (qsa_attn_nsplit_override != null) qsaAttnNSplit() else if (use_nax_split) qsaNaxSplitNSplit(seq_len) else qsaAttnNSplit();
    const bk = if (use_nax_split) @as(c_int, 32) else qsaAttnBk();
    const scl_data = [_]f32{attn_scale};
    const one = [_]c_int{1};
    const scl = mlx.mlx_array_new_data(&scl_data, &one, 1, .float32);
    defer _ = mlx.mlx_array_free(scl);

    const key = QsaAttnCfgKey{
        .q_shape = ShapeKey.from(qs),
        .h_kv = h_kv,
        .bits = kvin.bits,
        .gs = kvin.gs,
        .sym_i8 = sym_i8,
        .nsg = nsg,
        .nsplit = nsplit,
        .bk = bk,
        .ratio = ratio,
        .nax = use_nax_split,
        .dtype = .bfloat16,
    };
    const cfgs: [2]mlx.mlx_fast_metal_kernel_config = qsa_attn_cfgs.get(key) orelse blk: {
        // Split pass: one threadgroup per (row, kv head, split).
        const config = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(config);
        const acc_shape = [_]c_int{ qs[0] * qs[1], seq_len, nsplit, 256 };
        const ml_shape = [_]c_int{ qs[0] * qs[1], seq_len, nsplit, 2 };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &acc_shape, 4, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &ml_shape, 4, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, seq_len * 32, h_kv * nsg, qs[0] * nsplit));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, 32, nsg, 1));
        if (use_nax_split) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "GQA", gqa));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "PAIR", 0));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "NSPLIT", nsplit));
        } else {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "T", .bfloat16));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "NSG", nsg));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "BK", bk));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "RATIO", ratio));
            if (sym_i8) {
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "GS", @intCast(kvin.gs)));
            } else if (!dense) {
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "BITS", @intCast(kvin.bits)));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "GS", @intCast(kvin.gs)));
            }
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "NSPLIT", nsplit));
        }

        // Merge pass: one threadgroup per (q head, row), 256 threads.
        const mconfig = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(mconfig);
        const o_shape = [_]c_int{ qs[0], qs[1], seq_len, 256 };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(mconfig, &o_shape, 4, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(mconfig, 256, seq_len, qs[0] * qs[1]));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(mconfig, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(mconfig, "T", .bfloat16));

        qsa_attn_cfgs.put(key, .{ config, mconfig });
        break :blk .{ config, mconfig };
    };

    if (use_nax_split) {
        if (two_seg) {
            inputs_arr[0] = q_rope;
            inputs_arr[1] = kvin.arrays[2];
            inputs_arr[2] = kvin.arrays[3];
            inputs_arr[3] = kvin.arrays[0];
            inputs_arr[4] = kvin.arrays[1];
            inputs_arr[5] = scl;
            inputs_arr[6] = blocks[0];
        } else {
            inputs_arr[0] = q_rope;
            inputs_arr[1] = kvin.arrays[0];
            inputs_arr[2] = kvin.arrays[1];
            inputs_arr[3] = scl;
            inputs_arr[4] = blocks[0];
        }
    } else {
        inputs_arr[0] = q_rope;
        inputs_arr[1] = scl;
        inputs_arr[2] = blocks[0];
        @memcpy(inputs_arr[3..][0..kvin.n], kvin.arrays[0..kvin.n]);
    }
    var qc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(qc);
    var bst = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bst);
    var meta_arr: mlx.mlx_array = .{ .ctx = null };
    defer if (meta_arr.ctx != null) {
        _ = mlx.mlx_array_free(meta_arr);
    };
    if (n > 1) {
        // The kernel computes the q and block offsets itself: q [N, Hq, S, 256] and blocks [N, S, KB], contiguous.
        try mlx.check(mlx.mlx_contiguous(&qc, q_rope, false, s));
        const bvec = mlx.mlx_vector_array_new_data(blocks.ptr, n);
        defer _ = mlx.mlx_vector_array_free(bvec);
        try mlx.check(mlx.mlx_concatenate_axis(&bst, bvec, 0, s));
        const meta_len: c_int = if (sym_i8) 4 + 2 * QSA_ATTN_SYM8_SLOTS_MAX else if (dense) @intCast(meta.len) else 12;
        meta_arr = mlx.mlx_array_new_data(&meta, &[_]c_int{meta_len}, 1, .int32);
        inputs_arr[0] = qc;
        inputs_arr[2] = bst;
        inputs_arr[27] = meta_arr;
        if (sym_i8) {
            for (n..QSA_ATTN_SYM8_SLOTS_MAX) |i| inputs_arr[3 + 4 * i ..][0..4].* = kvin.arrays[0..4].*;
        } else if (dense) {
            for (n..QSA_ATTN_DSLOTS_MAX) |i| inputs_arr[3 + 2 * i ..][0..2].* = kvin.arrays[0..2].*;
        } else {
            for (n..4) |i| inputs_arr[3 + 6 * i ..][0..6].* = kvin.arrays;
        }
    }
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs_arr, if (n > 1) 28 else 3 + kvin.n);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    var parts_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(parts_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&parts_vec, kernel, inputs_vec, cfgs[0], s));
    if (mlx.mlx_vector_array_size(parts_vec) != 2) return error.MetalKernelBadOutputCount;
    var pacc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pacc);
    var pml = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pml);
    try mlx.check(mlx.mlx_vector_array_get(&pacc, parts_vec, 0));
    try mlx.check(mlx.mlx_vector_array_get(&pml, parts_vec, 1));

    const merge_in = [_]mlx.mlx_array{ pacc, pml };
    const merge_vec = mlx.mlx_vector_array_new_data(&merge_in, merge_in.len);
    defer _ = mlx.mlx_vector_array_free(merge_vec);
    var outputs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, merge_kernel, merge_vec, cfgs[1], s));
    if (mlx.mlx_vector_array_size(outputs_vec) != 1) return error.MetalKernelBadOutputCount;
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&out, outputs_vec, 0));
    // One bit per arm: width bucket (+4 dense, +10 sym8) for one view, bit 8/9/14 for slot launches.
    if (n > 1) {
        const slot_bit: u5 = if (sym_i8) 14 else 8 + @as(u5, @intFromBool(dense));
        if (qsa_attn_engaged_bits.take(slot_bit)) {
            var kv_lo: i32 = meta[4];
            var kv_hi: i32 = meta[4];
            for (1..n) |i| {
                kv_lo = @min(kv_lo, meta[4 + 2 * i]);
                kv_hi = @max(kv_hi, meta[4 + 2 * i]);
            }
            log.info(
                "[qsa-attn] engaged (slots={d} S={d} kv={d}..{d} kv-bits={d}/gs{d}{s} gqa={d} bk={d} nsplit={d} tgs={d})\n",
                .{ n, seq_len, kv_lo, kv_hi, kvin.bits, kvin.gs, if (sym_i8) ":sym_i8" else "", gqa, bk, nsplit, seq_len * h_kv * nsplit * @as(c_int, @intCast(n)) },
            );
        }
    } else if (qsa_attn_engaged_bits.take(qsaWidthBucket(seq_len) + @as(u5, if (sym_i8) 10 else if (dense) 4 else 0))) {
        log.info(
            "[qsa-attn] engaged ({s}S={d} kv={d} kv-bits={d}/gs{d}{s} gqa={d} bk={d} nsplit={d} tgs={d})\n",
            .{ if (use_nax_split) "nax-split " else "", seq_len, kv, kvin.bits, kvin.gs, if (sym_i8) ":sym_i8" else "", gqa, bk, nsplit, seq_len * h_kv * nsplit },
        );
    }
    return out;
}

/// What served one single-slot QSA call: the output and its cost-trace bit
/// (1 fused, 2 decode gather, 4 union gather, 8 prefill gather, 16 mask).
pub const QsaSlotServed = struct { out: mlx.mlx_array, cost_bit: u8 };

/// One single-slot qwen4_exp QSA attention call: the arms in the order the forward tries
/// them. The indexer set `blocks` (per-row selection) or `mask.*` (dense `[S, kv]`). A
/// declined gather builds the mask here and writes it back so later layers reuse it.
pub fn qsaSlotAttn(
    s: mlx.mlx_stream,
    q_rope: mlx.mlx_array,
    kv_view: *const DenseKVView,
    blocks: mlx.mlx_array,
    mask: *mlx.mlx_array,
    arms: *QsaArmCounts,
    seq_len: c_int,
    ratio: c_int,
    attn_scale: f32,
) !QsaSlotServed {
    return qsaSlotAttnWithPlace(s, q_rope, kv_view, blocks, mask, arms, seq_len, ratio, attn_scale, null);
}

fn kvLenOfView(kv_view: *const DenseKVView) c_int {
    if (kv_view.isQuant() and kv_view.k_triple_q.ctx != null) return mlx.getShape(kv_view.k_triple_q)[2];
    return mlx.getShape(kv_view.k)[2];
}

fn kvHeadsOfView(kv_view: *const DenseKVView) c_int {
    if (kv_view.isQuant() and kv_view.k_triple_q.ctx != null) return mlx.getShape(kv_view.k_triple_q)[1];
    return mlx.getShape(kv_view.k)[1];
}

pub fn qsaSlotAttnWithPlace(
    s: mlx.mlx_stream,
    q_rope: mlx.mlx_array,
    kv_view: *const DenseKVView,
    blocks: mlx.mlx_array,
    mask: *mlx.mlx_array,
    arms: *QsaArmCounts,
    seq_len: c_int,
    ratio: c_int,
    attn_scale: f32,
    head_place: ?*const HeadPlace,
) !QsaSlotServed {
    const standin_sdpa = qwen4Standin().attn_sdpa;
    const qsa_ok = blocks.ctx != null and mask.ctx == null and !standin_sdpa;
    const kv_len = kvLenOfView(kv_view);
    if (head_place) |hp| {
        if (qsa_ok and seq_len == 1 and kv_view.isSym8() and !hp.scratch_active) {
            if (try qsaDecodeSym8(s, q_rope, kv_view, blocks, ratio, attn_scale, hp.live_end, hp.dead_end, @intCast(MTP_MAX_DEPTH))) |g| {
                if (arms_mod.qsa_dec_engaged_bits.take(2)) log.info("[qsa-dec] engaged sym_i8/gs16 (kv={d})\n", .{kv_len});
                return qsaSlotGathered(arms, seq_len, g, 2);
            }
        }
        if (qsa_ok and seq_len == 1 and !kv_view.isQuant()) {
            if (hp.scratch_active) {
                if (hp.draft_k.ctx != null and hp.draft_v.ctx != null) {
                    const placed_draft = if (kv_view.has_split_prefix)
                        try qsa_decode.attendPlacedDraftTwoSeg(s, q_rope, kv_view.prefix_k, kv_view.prefix_v, kv_view.tail_k, kv_view.tail_v, hp.draft_k, hp.draft_v, blocks, ratio, attn_scale, hp.live_end)
                    else
                        try qsa_decode.attendPlacedDraft(s, q_rope, kv_view.k, kv_view.v, hp.draft_k, hp.draft_v, blocks, ratio, attn_scale, hp.live_end);
                    if (placed_draft) |g| {
                        if (arms_mod.qsa_dec_engaged_bits.take(0)) log.info("[qsa-dec] engaged (kv={d})\n", .{kv_len});
                        return qsaSlotGathered(arms, seq_len, g, 2);
                    }
                }
                return error.MtpScratchDeclined;
            } else {
                const placed_dec = if (kv_view.has_split_prefix)
                    try qsa_decode.attendPlacedTwoSeg(s, q_rope, kv_view.prefix_k, kv_view.prefix_v, kv_view.tail_k, kv_view.tail_v, blocks, ratio, attn_scale, hp.live_end, hp.dead_end, @intCast(MTP_MAX_DEPTH))
                else
                    try qsa_decode.attendPlaced(s, q_rope, kv_view.k, kv_view.v, blocks, ratio, attn_scale, hp.live_end, hp.dead_end, @intCast(MTP_MAX_DEPTH));
                if (placed_dec) |g| {
                    if (arms_mod.qsa_dec_engaged_bits.take(0)) log.info("[qsa-dec] engaged (kv={d})\n", .{kv_len});
                    return qsaSlotGathered(arms, seq_len, g, 2);
                }
            }
        }
        if (hp.scratch_active) return error.MtpScratchDeclined;
        arms.note(.mask);
        if (mask.ctx == null) {
            const bm = try qsaMaskFromBlocks(s, blocks, kv_len, ratio);
            defer _ = mlx.mlx_array_free(bm);
            mask.* = try headPlaceVisibility(s, bm, hp, ratio, kv_len);
        }
        if (standin_sdpa) return .{ .out = try standinRef(q_rope), .cost_bit = 16 };
        var dv = kv_view.*;
        defer if (dv.owned and kv_view.k.ctx == null) dv.deinit();
        const dk_v = try dv.dense(s);
        return .{ .out = try qsaMaskArm(s, q_rope, dk_v.k, dk_v.v, attn_scale, mask.*), .cost_bit = 16 };
    }
    const verify_w = seq_len >= 2 and seq_len < FUSED256_MIN_Q_LEN;
    // Three arms, three independent widths: `qsaAttnMinS` gates the fused kernel only
    // (gating the whole block on it dropped S=2..5 onto the dense mask).
    if (qsa_ok and seq_len >= qsaAttnMinS() and seq_len < FUSED256_MIN_Q_LEN) {
        // One fused dispatch per layer: each row indexes its own selection + tail.
        if (try qsaSparseAttn(s, q_rope, kv_view, blocks, ratio, attn_scale)) |g| return qsaSlotGathered(arms, seq_len, g, 1);
    }
    if (qsa_ok and seq_len == 1 and kv_view.isSym8()) {
        if (try qsaDecodeSym8(s, q_rope, kv_view, blocks, ratio, attn_scale, null, 0, 0)) |g| {
            if (arms_mod.qsa_dec_engaged_bits.take(2)) log.info("[qsa-dec] engaged sym_i8/gs16 (kv={d})\n", .{kv_len});
            return qsaSlotGathered(arms, seq_len, g, 2);
        }
        if (try qsaSparseAttnFloor(s, q_rope, kv_view[0..1], &.{blocks}, ratio, attn_scale, 1)) |g| return qsaSlotGathered(arms, seq_len, g, 1);
    }
    if (qsa_ok and seq_len == 1 and !kv_view.isQuant()) {
        const dec = if (kv_view.has_split_prefix)
            try qsa_decode.attendTwoSeg(s, q_rope, kv_view.prefix_k, kv_view.prefix_v, kv_view.tail_k, kv_view.tail_v, blocks, ratio, attn_scale)
        else
            (try qsa_decode.attend(s, q_rope, kv_view.k, kv_view.v, blocks, ratio, attn_scale)) orelse
                try qsa_decode_cuda.attend(s, q_rope, kv_view.k, kv_view.v, blocks, ratio, attn_scale);
        if (dec) |g| {
            if (arms_mod.qsa_dec_engaged_bits.take(0)) log.info("[qsa-dec] engaged (kv={d})\n", .{kv_len});
            return qsaSlotGathered(arms, seq_len, g, 2);
        }
    }
    if (qsa_ok and seq_len == 1) {
        // Decode width: subset triples (or dense rows) → subset
        // dequant -> dense SDPA over K'<<kv. Declines to the mask arm.
        if (try qsaDecodeGatherAttn(s, q_rope, kv_view, blocks, ratio, attn_scale)) |g| return qsaSlotGathered(arms, seq_len, g, 2);
    }
    if (qsa_ok and verify_w and !kv_view.isQuant()) {
        // CUDA: each verify row attends its own picks and tail; the mask arm read the whole cache.
        if (try qsa_decode_cuda.attend(s, q_rope, kv_view.k, kv_view.v, blocks, ratio, attn_scale)) |g| {
            if (arms_mod.qsa_dec_engaged_bits.take(1)) log.info("[qsa-dec] verify rows engaged (S={d} kv={d})\n", .{ seq_len, kv_len });
            return qsaSlotGathered(arms, seq_len, g, 4);
        }
    }
    if (qsa_ok and verify_w) {
        // Verify widths 2..15: the union of the block's rows' selections + tail. The
        // fused kernel's fallback for any width it declines.
        if (try qsaVerifyGatherAttn(s, q_rope, kv_view, blocks, ratio, attn_scale)) |g| return qsaSlotGathered(arms, seq_len, g, 4);
    }
    // The prefill kernel has no q_len floor of its own; a verify-width
    // selection must never fall into it (it walks the WHOLE cache).
    if (seq_len >= FUSED256_MIN_Q_LEN and blocks.ctx != null and !standin_sdpa) {
        if (try qsaPrefillGatherProfiledView(s, q_rope, kv_view, attn_scale, blocks, ratio)) |g| return qsaSlotGathered(arms, seq_len, g, 8);
    }
    // The dense [S, kv] mask arm reads `k`/`v` — on a quantized cache that is what
    // EVALUATES the whole-range dequant graph `updateAffine`/`dense` built, per layer per forward.
    arms.note(.mask);
    if (mask.ctx == null) mask.* = try qsaMaskFromBlocks(s, blocks, kv_len, ratio);
    if (standin_sdpa) return .{ .out = try standinRef(q_rope), .cost_bit = 16 };
    var dv = kv_view.*;
    defer if (dv.owned and kv_view.k.ctx == null) dv.deinit();
    const dk_v = try dv.dense(s);
    return .{ .out = try qsaMaskArm(s, q_rope, dk_v.k, dk_v.v, attn_scale, mask.*), .cost_bit = 16 };
}

fn qsaSlotGathered(arms: *QsaArmCounts, seq_len: c_int, out: mlx.mlx_array, cost_bit: u8) QsaSlotServed {
    arms.noteGather(seq_len);
    return .{ .out = out, .cost_bit = cost_bit };
}

/// `gatherQsa256` / `gatherQsa256TwoSeg` / `gatherQsa256SymI8` with the `QWEN4_PROFILE_QSA` timer around it.
fn qsaPrefillGatherProfiledView(s: mlx.mlx_stream, q_rope: mlx.mlx_array, kv_view: *const DenseKVView, attn_scale: f32, blocks: mlx.mlx_array, ratio: c_int) !?mlx.mlx_array {
    const prof = env.on(.QWEN4_PROFILE_QSA);
    var clk: ProfClock = undefined;
    if (prof) {
        try mlx.check(mlx.mlx_array_eval(q_rope));
        clk = ProfClock.init();
    }
    const kv_len = kvLenOfView(kv_view);
    const gathered: ?mlx.mlx_array = blk: {
        if (kv_view.isSym8()) {
            const qs = mlx.getShape(q_rope);
            const h_kv = kvHeadsOfView(kv_view);
            const gqa: c_int = if (h_kv > 0 and @rem(qs[1], h_kv) == 0) @divExact(qs[1], h_kv) else 0;
            const kb: c_int = if (mlx.mlx_array_ndim(blocks) == 3) mlx.getShape(blocks)[2] else 0;
            if (qsa_gather.qsaPackedGatherServesView(kv_view, gqa, qs[2], kv_len, kb, ratio)) {
                if (try qsa_gather.gatherQsa256SymI8(s, q_rope, kv_view, attn_scale, blocks, ratio)) |g| break :blk g;
            }
            var dv = kv_view.*;
            defer if (dv.owned and kv_view.k.ctx == null) dv.deinit();
            const dk_v = try dv.dense(s);
            break :blk try gatherQsa256(s, q_rope, dk_v.k, dk_v.v, attn_scale, blocks, ratio);
        }
        if (kv_view.has_split_prefix) {
            break :blk try qsa_gather.gatherQsa256TwoSeg(s, q_rope, kv_view.prefix_k, kv_view.prefix_v, kv_view.tail_k, kv_view.tail_v, attn_scale, blocks, ratio);
        }
        break :blk try gatherQsa256(s, q_rope, kv_view.k, kv_view.v, attn_scale, blocks, ratio);
    };
    if (prof) if (gathered) |g| {
        try mlx.check(mlx.mlx_array_eval(g));
        log.info("[qsa-prof] gather S={d} kv={d}: {d:.2} ms\n", .{ mlx.getShape(q_rope)[2], kv_len, @as(f64, @floatFromInt(clk.lap())) / 1e6 });
    };
    return gathered;
}

// ── tests ──

pub fn qsaAttnCfgBuilds() usize {
    return qsa_attn_cfgs.builds;
}

// ── Fused sparse attention at verify widths and batched decode (msv_attn_qsa256_q) ──

/// Build a KVCache whose view is a strided slice of a larger capacity buffer (the shape the serving path hands the kernel).
pub fn qsaAttnCacheFixture(
    alloc: std.mem.Allocator,
    s: mlx.mlx_stream,
    k_dense: mlx.mlx_array,
    v_dense: mlx.mlx_array,
    kv: c_int,
    split: c_int,
    cfg: kv_quant.KVQuantConfig,
    cache: *KVCache,
) !DenseKVView {
    _ = alloc;
    const st = [_]c_int{ 1, 1, 1, 1 };
    var k0 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k0);
    var v0 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v0);
    const ks = mlx.getShape(k_dense);
    try mlx.check(mlx.mlx_slice(&k0, k_dense, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ ks[0], ks[1], split, ks[3] }, 4, &st, 4, s));
    try mlx.check(mlx.mlx_slice(&v0, v_dense, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ ks[0], ks[1], split, ks[3] }, 4, &st, 4, s));
    var first = try cache.update(0, k0, v0, s, 0);
    first.deinit();
    var k1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k1);
    var v1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v1);
    try mlx.check(mlx.mlx_slice(&k1, k_dense, &[_]c_int{ 0, 0, split, 0 }, 4, &[_]c_int{ ks[0], ks[1], kv, ks[3] }, 4, &st, 4, s));
    try mlx.check(mlx.mlx_slice(&v1, v_dense, &[_]c_int{ 0, 0, split, 0 }, 4, &[_]c_int{ ks[0], ks[1], kv, ks[3] }, 4, &st, 4, s));
    _ = cfg;
    return try cache.update(0, k1, v1, s, 0);
}

test "qsa sparse attn: one fused dispatch equals the union gather at verify widths (affine-8 strided cache; dense served)" {
    // The bar is two bf16 ulps at the reference's own scale (an ulp is relative, so a constant
    // bar only works at one output scale), plus cosine against a wrong key set.
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const ta = std.testing.allocator;
    const ratio: c_int = 4;
    var prng = std.Random.DefaultPrng.init(0x5A17_C0DE);
    const rnd = prng.random();

    qsa_attn_min_s_override = 1;
    defer qsa_attn_min_s_override = null;

    const cases = [_]struct { s: c_int, kv: c_int, kb: c_int, hq: c_int, hkv: c_int }{
        // Decode width: NSPLIT hits the ceiling, most splits are empty.
        .{ .s = 1, .kv = 4096, .kb = 64, .hq = 24, .hkv = 2 },
        .{ .s = 1, .kv = 70000, .kb = 512, .hq = 24, .hkv = 2 },
        .{ .s = 3, .kv = 62000, .kb = 512, .hq = 24, .hkv = 2 },
        // Tile count far below NSPLIT.
        .{ .s = 2, .kv = 1024, .kb = 512, .hq = 24, .hkv = 2 },
        .{ .s = 15, .kv = 70000, .kb = 512, .hq = 24, .hkv = 2 },
        .{ .s = 2, .kv = 4096, .kb = 64, .hq = 24, .hkv = 2 },
        .{ .s = 6, .kv = 4096, .kb = 64, .hq = 24, .hkv = 2 },
        .{ .s = 15, .kv = 4096, .kb = 64, .hq = 24, .hkv = 2 },
        .{ .s = 6, .kv = 20000, .kb = 128, .hq = 24, .hkv = 2 },
        .{ .s = 15, .kv = 20000, .kb = 128, .hq = 12, .hkv = 1 },
        .{ .s = 2, .kv = 70000, .kb = 512, .hq = 24, .hkv = 2 },
        .{ .s = 6, .kv = 70000, .kb = 512, .hq = 24, .hkv = 2 },
        // Fewer visible blocks than the budget: the INT_MAX pads must never be read.
        .{ .s = 6, .kv = 4096, .kb = 2048, .hq = 24, .hkv = 2 },
    };

    for (cases) |c| {
        const q_shape = [_]c_int{ 1, c.hq, c.s, 256 };
        const kv_shape = [_]c_int{ 1, c.hkv, c.kv, 256 };
        const q = try attn256RandBf16(rnd, &q_shape, s);
        defer _ = mlx.mlx_array_free(q);
        const k_dense = try testRandWeightBf16(rnd, &kv_shape, s);
        defer _ = mlx.mlx_array_free(k_dense);
        const v_dense = try testRandWeightBf16(rnd, &kv_shape, s);
        defer _ = mlx.mlx_array_free(v_dense);

        const blocks_host = try qsaVerifyBlocksHost(ta, rnd, c.s, c.kv, c.kb, ratio);
        defer ta.free(blocks_host);
        const bshape = [_]c_int{ 1, c.s, c.kb };
        const blocks = mlx.mlx_array_new_data(blocks_host.ptr, &bshape, 3, .int32);
        defer _ = mlx.mlx_array_free(blocks);
        const mask = try qsaMaskFromBlocks(s, blocks, c.kv, ratio);
        defer _ = mlx.mlx_array_free(mask);
        const scale: f32 = 1.0 / 16.0;

        // Dense arm: the bf16 variant of the same split-K kernel serves a dense cache.
        var dview = DenseKVView{ .k = k_dense, .v = v_dense, .owned = false };
        const ref_d = try attn256Reference(q, k_dense, v_dense, scale, "array", mask, s);
        defer _ = mlx.mlx_array_free(ref_d);
        {
            const got_f = (try qsaSparseAttn(s, q, &dview, blocks, ratio, scale)) orelse return error.SparseAttnDeclined;
            defer _ = mlx.mlx_array_free(got_f);
            const fd = try attn256MaxDiff(got_f, ref_d, s);
            const fc = try attn256Cosine(got_f, ref_d, s);
            const f_bar = try attn256UlpBar(ref_d, s);
            std.debug.print("[qsa-attn] S={d} kv={d} kb={d} gqa={d} dense fused: max diff {d:.6} cos {d:.7} (bar {d:.6})\n", .{ c.s, c.kv, c.kb, @divExact(c.hq, c.hkv), fd, fc, f_bar });
            try std.testing.expect(fc > 0.99999);
            try std.testing.expect(fd <= f_bar);
        }
        if (try qsaVerifyGatherAttn(s, q, &dview, blocks, ratio, scale)) |got_d| {
            defer _ = mlx.mlx_array_free(got_d);
            const dd = try attn256MaxDiff(got_d, ref_d, s);
            const dc = try attn256Cosine(got_d, ref_d, s);
            const d_bar = try attn256UlpBar(ref_d, s);
            std.debug.print("[qsa-attn] S={d} kv={d} kb={d} gqa={d} dense->union gather: max diff {d:.6} cos {d:.7} (bar {d:.6})\n", .{ c.s, c.kv, c.kb, @divExact(c.hq, c.hkv), dd, dc, d_bar });
            try std.testing.expect(dc > 0.99999);
            try std.testing.expect(dd <= d_bar);
        }

        // Packed arm: a real affine-8 cache, filled in two appends so the view is strided.
        var cache = try KVCache.initWithConfig(ta, 1, kv_quant.KVQuantConfig.affine(8));
        defer cache.deinit();
        var view = try qsaAttnCacheFixture(ta, s, k_dense, v_dense, c.kv, @divTrunc(c.kv, 2), kv_quant.KVQuantConfig.affine(8), &cache);
        defer view.deinit();
        try std.testing.expect(view.has_quant_triple);
        try std.testing.expectEqual(c.kv, mlx.getShape(view.k)[2]);

        const got_q = (try qsaSparseAttn(s, q, &view, blocks, ratio, scale)) orelse return error.SparseAttnDeclined;
        defer _ = mlx.mlx_array_free(got_q);
        // Reference reads the cache's own dequantized rows.
        const ref_q = try attn256Reference(q, view.k, view.v, scale, "array", mask, s);
        defer _ = mlx.mlx_array_free(ref_q);
        const qd = try attn256MaxDiff(got_q, ref_q, s);
        const qc = try attn256Cosine(got_q, ref_q, s);
        const q_bar = try attn256UlpBar(ref_q, s);
        std.debug.print("[qsa-attn] S={d} kv={d} kb={d} gqa={d} affine-8: max diff {d:.6} cos {d:.7} (bar {d:.6})\n", .{ c.s, c.kv, c.kb, @divExact(c.hq, c.hkv), qd, qc, q_bar });
        try std.testing.expect(qc > 0.99999);
        try std.testing.expect(qd <= q_bar);

        // The two shipping arms must not disagree with each other.
        if (qsaVerifyGatherAttn(s, q, &view, blocks, ratio, scale) catch null) |gather| {
            defer _ = mlx.mlx_array_free(gather);
            const ac = try attn256Cosine(got_q, gather, s);
            try std.testing.expect(ac > 0.99999);
        }
    }
}

test "qsa sparse attn: the split-K merge is invariant in the split count (1, 8, 64)" {
    // Splitting a row's key range and recombining the per-split online-softmax states must be
    // exact: a wrong merge would move the answer with NSPLIT. NSPLIT = 1 is the control.
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const ta = std.testing.allocator;
    const ratio: c_int = 4;
    var prng = std.Random.DefaultPrng.init(0x5B17_C0DE);
    const rnd = prng.random();

    const seq: c_int = 6;
    const kv: c_int = 20000;
    const kb: c_int = 128;
    const q = try attn256RandBf16(rnd, &[_]c_int{ 1, 24, seq, 256 }, s);
    defer _ = mlx.mlx_array_free(q);
    const k_dense = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, kv, 256 }, s);
    defer _ = mlx.mlx_array_free(k_dense);
    const v_dense = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, kv, 256 }, s);
    defer _ = mlx.mlx_array_free(v_dense);
    const blocks_host = try qsaVerifyBlocksHost(ta, rnd, seq, kv, kb, ratio);
    defer ta.free(blocks_host);
    const blocks = mlx.mlx_array_new_data(blocks_host.ptr, &[_]c_int{ 1, seq, kb }, 3, .int32);
    defer _ = mlx.mlx_array_free(blocks);
    const mask = try qsaMaskFromBlocks(s, blocks, kv, ratio);
    defer _ = mlx.mlx_array_free(mask);
    const scale: f32 = 1.0 / 16.0;

    var cache = try KVCache.initWithConfig(ta, 1, kv_quant.KVQuantConfig.affine(8));
    defer cache.deinit();
    var view = try qsaAttnCacheFixture(ta, s, k_dense, v_dense, kv, @divTrunc(kv, 2), kv_quant.KVQuantConfig.affine(8), &cache);
    defer view.deinit();
    const ref = try attn256Reference(q, view.k, view.v, scale, "array", mask, s);
    defer _ = mlx.mlx_array_free(ref);
    const bar = try attn256UlpBar(ref, s);

    defer qsa_attn_nsplit_override = null;
    var base: ?mlx.mlx_array = null;
    defer if (base) |b| {
        _ = mlx.mlx_array_free(b);
    };
    for ([_]c_int{ 1, 8, 64 }) |ns| {
        qsa_attn_nsplit_override = ns;
        try std.testing.expectEqual(ns, qsaAttnNSplit());
        const got = (try qsaSparseAttn(s, q, &view, blocks, ratio, scale)) orelse return error.SparseAttnDeclined;
        defer _ = mlx.mlx_array_free(got);
        const d = try attn256MaxDiff(got, ref, s);
        const c = try attn256Cosine(got, ref, s);
        std.debug.print("[qsa-attn] nsplit={d}: max diff {d:.6} cos {d:.7} (bar {d:.6})\n", .{ ns, d, c, bar });
        try std.testing.expect(c > 0.99999);
        try std.testing.expect(d <= bar);
        if (base) |b| {
            const cc = try attn256Cosine(got, b, s);
            try std.testing.expect(cc > 0.99999);
        } else {
            var keep = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&keep, got));
            base = keep;
        }
    }
}

test "qsa sparse attn: NSPLIT is one MEASURED constant, and the width floor binds the DISPATCH" {
    defer qsa_attn_nsplit_override = null;
    qsa_attn_nsplit_override = null;
    try std.testing.expectEqual(QSA_ATTN_NSPLIT_DEFAULT, qsaAttnNSplit());
    try std.testing.expectEqual(@as(c_int, 16), QSA_ATTN_NSPLIT_DEFAULT);
    qsa_attn_nsplit_override = 8;
    try std.testing.expectEqual(@as(c_int, 8), qsaAttnNSplit());
    qsa_attn_nsplit_override = 5;
    try std.testing.expectEqual(@as(c_int, 8), qsaAttnNSplit());
    qsa_attn_nsplit_override = 1000;
    try std.testing.expectEqual(QSA_ATTN_MAX_NSPLIT, qsaAttnNSplit());
    qsa_attn_nsplit_override = null;

    defer qsa_attn_bk_override = null;
    try std.testing.expectEqual(QSA_ATTN_BK, qsaAttnBk());
    // BK must be a multiple of 8; 12 is rejected back to the default.
    qsa_attn_bk_override = 12;
    try std.testing.expectEqual(QSA_ATTN_BK, qsaAttnBk());
    qsa_attn_bk_override = 0;
    try std.testing.expectEqual(QSA_ATTN_BK, qsaAttnBk());
    qsa_attn_bk_override = 64;
    try std.testing.expectEqual(QSA_ATTN_BK, qsaAttnBk());
    qsa_attn_bk_override = 8;
    try std.testing.expectEqual(@as(c_int, 8), qsaAttnBk());
    try std.testing.expect(256 * (8 + 8) * 2 <= 10 * 1024);
    qsa_attn_bk_override = null;

    defer qsa_attn_min_s_override = null;
    qsa_attn_min_s_override = null;
    try std.testing.expectEqual(@as(c_int, 2), QSA_ATTN_MIN_S_DEFAULT);
    try std.testing.expectEqual(@as(c_int, 2), qsaAttnMinS());
    qsa_attn_min_s_override = 1;
    try std.testing.expectEqual(@as(c_int, 1), qsaAttnMinS());
}

test "qsa dispatch: each arm's width floor is its own (MIN_S never moves the union gather)" {
    // `qsa_attn_min_s_override` narrows the fused kernel and must not decide what serves the
    // widths it gives up. Modelled as the dispatch's own predicates.
    const Arm = enum { fused, decode_gather, union_gather, dense_mask };
    const pick = struct {
        fn f(quant: bool, seq_len: c_int, min_s: c_int) Arm {
            if (qsaSparseAttnServes(quant, seq_len, min_s)) return .fused;
            if (seq_len == 1) return .decode_gather;
            if (seq_len >= 2 and seq_len < FUSED256_MIN_Q_LEN) return .union_gather;
            return .dense_mask;
        }
    }.f;

    try std.testing.expectEqual(Arm.decode_gather, pick(true, 1, QSA_ATTN_MIN_S_DEFAULT));
    for ([_]c_int{ 2, 3, 6, 15 }) |sq| try std.testing.expectEqual(Arm.fused, pick(true, sq, QSA_ATTN_MIN_S_DEFAULT));
    try std.testing.expectEqual(Arm.dense_mask, pick(true, FUSED256_MIN_Q_LEN, QSA_ATTN_MIN_S_DEFAULT));

    // MIN_S=6: S=2..5 must land on the union gather, never on the dense mask.
    try std.testing.expectEqual(Arm.decode_gather, pick(true, 1, 6));
    for ([_]c_int{ 2, 3, 4, 5 }) |sq| try std.testing.expectEqual(Arm.union_gather, pick(true, sq, 6));
    for ([_]c_int{ 6, 15 }) |sq| try std.testing.expectEqual(Arm.fused, pick(true, sq, 6));

    try std.testing.expectEqual(Arm.fused, pick(true, 1, 1));

    const off = FUSED256_MIN_Q_LEN;
    try std.testing.expectEqual(Arm.decode_gather, pick(true, 1, off));
    for ([_]c_int{ 2, 3, 6, 15 }) |sq| try std.testing.expectEqual(Arm.union_gather, pick(true, sq, off));
}

test "qsa dispatch: a DENSE KV cache at a verify width takes the split-K verify kernel, never the prefill kernel" {
    // `--kv-quant off` at 16k decoded 77.7 tok/s against 93.6 at the same acceptance: on a
    // dense cache `qsaSparseAttn`'s arm was `gatherQsa256`, the prefill kernel (8 threadgroups
    // at S=4). The dense arm now keeps the verify kernel's split-K grid, and
    // the seam's false hands dense KV back to the mask / union gather arms.
    // Hermetic: the arm choice is a pure predicate.
    defer qsa_attn_dense_override = null;
    qsa_attn_dense_override = null;
    const min_s = QSA_ATTN_MIN_S_DEFAULT;
    for ([_]c_int{ 2, 3, 4, 5, 6, 7, 8, 15 }) |sq| {
        try std.testing.expect(qsaSparseAttnServes(true, sq, min_s));
        try std.testing.expect(qsaSparseAttnServes(false, sq, min_s));
    }
    try std.testing.expect(!qsaSparseAttnServes(true, 1, min_s));
    try std.testing.expect(!qsaSparseAttnServes(true, FUSED256_MIN_Q_LEN, min_s));
    try std.testing.expect(!qsaSparseAttnServes(false, 1, min_s));
    try std.testing.expect(!qsaSparseAttnServes(false, FUSED256_MIN_Q_LEN, min_s));
    try std.testing.expect(qsaSparseAttnServes(true, 1, 1));
    try std.testing.expect(qsaSparseAttnServes(false, 1, 1));

    // The dense kill switch moves dense KV only.
    qsa_attn_dense_override = false;
    for ([_]c_int{ 2, 6, 15 }) |sq| {
        try std.testing.expect(qsaSparseAttnServes(true, sq, min_s));
        try std.testing.expect(!qsaSparseAttnServes(false, sq, min_s));
    }
}

test "qsa sparse attn: gqa tile reuse is invariant — one kv head serving 12 q heads equals 12 serving one each" {
    // The kernel dequantizes each K/V element once per threadgroup and feeds it to all `gqa`
    // rows: gqa 12 (tile reuse) vs gqa 1 (12 identical kv heads) must agree exactly.
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const ta = std.testing.allocator;
    const ratio: c_int = 4;
    const kv: c_int = 4096;
    const seq: c_int = 6;
    const kb: c_int = 64;
    var prng = std.Random.DefaultPrng.init(0x7EA_1EAF);
    const rnd = prng.random();

    const q = try attn256RandBf16(rnd, &[_]c_int{ 1, 12, seq, 256 }, s);
    defer _ = mlx.mlx_array_free(q);
    const k1 = try attn256RandBf16(rnd, &[_]c_int{ 1, 1, kv, 256 }, s);
    defer _ = mlx.mlx_array_free(k1);
    const v1 = try attn256RandBf16(rnd, &[_]c_int{ 1, 1, kv, 256 }, s);
    defer _ = mlx.mlx_array_free(v1);
    var k12 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k12);
    var v12 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v12);
    try mlx.check(mlx.mlx_broadcast_to(&k12, k1, &[_]c_int{ 1, 12, kv, 256 }, 4, s));
    try mlx.check(mlx.mlx_broadcast_to(&v12, v1, &[_]c_int{ 1, 12, kv, 256 }, 4, s));
    var k12c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k12c);
    var v12c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v12c);
    try mlx.check(mlx.mlx_contiguous(&k12c, k12, false, s));
    try mlx.check(mlx.mlx_contiguous(&v12c, v12, false, s));

    const bh = try qsaVerifyBlocksHost(ta, rnd, seq, kv, kb, ratio);
    defer ta.free(bh);
    const blocks = mlx.mlx_array_new_data(bh.ptr, &[_]c_int{ 1, seq, kb }, 3, .int32);
    defer _ = mlx.mlx_array_free(blocks);
    const scale: f32 = 1.0 / 16.0;

    // Both fixtures must be real quantized caches (a dense view takes the bf16 variant).
    const qcfg = kv_quant.KVQuantConfig.affine(8);
    var cache_r = try KVCache.initWithConfig(ta, 1, qcfg);
    defer cache_r.deinit();
    var v_reuse = try qsaAttnCacheFixture(ta, s, k1, v1, kv, @divTrunc(kv, 2), qcfg, &cache_r); // gqa 12
    defer v_reuse.deinit();
    try std.testing.expect(v_reuse.has_quant_triple);
    var cache_n = try KVCache.initWithConfig(ta, 1, qcfg);
    defer cache_n.deinit();
    var v_noreuse = try qsaAttnCacheFixture(ta, s, k12c, v12c, kv, @divTrunc(kv, 2), qcfg, &cache_n); // gqa 1
    defer v_noreuse.deinit();
    const a = (try qsaSparseAttn(s, q, &v_reuse, blocks, ratio, scale)) orelse return error.SparseAttnDeclined;
    defer _ = mlx.mlx_array_free(a);
    const b = (try qsaSparseAttn(s, q, &v_noreuse, blocks, ratio, scale)) orelse return error.SparseAttnDeclined;
    defer _ = mlx.mlx_array_free(b);
    try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(a, b, s));
}

test "qsa sparse attn: one fused dispatch replaces the arm's op chain (>= 100 ops over 12 layers)" {
    // A dispatch-count bar: twelve calls stand in for qwen4's twelve full-attention layers.
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const ta = std.testing.allocator;
    const ratio: c_int = 4;
    const kv: c_int = 20000;
    const seq: c_int = 6;
    const kb: c_int = 128;
    var prng = std.Random.DefaultPrng.init(0x0F5_C0DE);
    const rnd = prng.random();

    const q = try attn256RandBf16(rnd, &[_]c_int{ 1, 24, seq, 256 }, s);
    defer _ = mlx.mlx_array_free(q);
    const kd = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, kv, 256 }, s);
    defer _ = mlx.mlx_array_free(kd);
    const vd = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, kv, 256 }, s);
    defer _ = mlx.mlx_array_free(vd);
    const bh = try qsaVerifyBlocksHost(ta, rnd, seq, kv, kb, ratio);
    defer ta.free(bh);
    const blocks = mlx.mlx_array_new_data(bh.ptr, &[_]c_int{ 1, seq, kb }, 3, .int32);
    defer _ = mlx.mlx_array_free(blocks);
    const scale: f32 = 1.0 / 16.0;

    var cache = try KVCache.initWithConfig(ta, 1, kv_quant.KVQuantConfig.affine(8));
    defer cache.deinit();
    var view = try qsaAttnCacheFixture(ta, s, kd, vd, kv, @divTrunc(kv, 2), kv_quant.KVQuantConfig.affine(8), &cache);
    defer view.deinit();

    // Warm both arms first: the first call builds its cached config.
    if (try qsaSparseAttn(s, q, &view, blocks, ratio, scale)) |w| _ = mlx.mlx_array_free(w);
    if (qsaVerifyGatherAttn(s, q, &view, blocks, ratio, scale) catch null) |w| _ = mlx.mlx_array_free(w);

    const before_k = mlx.op_count.load(.monotonic);
    for (0..12) |_| {
        const o = (try qsaSparseAttn(s, q, &view, blocks, ratio, scale)) orelse return error.SparseAttnDeclined;
        _ = mlx.mlx_array_free(o);
    }
    const kernel_ops = mlx.op_count.load(.monotonic) - before_k;

    const before_g = mlx.op_count.load(.monotonic);
    for (0..12) |_| {
        const o = (qsaVerifyGatherAttn(s, q, &view, blocks, ratio, scale) catch null) orelse return error.VerifyGatherDeclined;
        _ = mlx.mlx_array_free(o);
    }
    const gather_ops = mlx.op_count.load(.monotonic) - before_g;

    std.debug.print("[qsa-attn] 12 layers S={d} kv={d}: kernel {d} ops, union gather {d} ops (saved {d})\n", .{ seq, kv, kernel_ops, gather_ops, gather_ops -| kernel_ops });
    try std.testing.expect(gather_ops > kernel_ops);
    try std.testing.expect(gather_ops - kernel_ops >= 100);
}

test "qsa sparse attn dense: bf16 cache views at decode and verify widths equal the masked reference (S 1..15, kv 2100..40000)" {
    // The dense arm must attend exactly the mask arm's key set (each row's own blocks + its own
    // causal tail) through any view the cache hands it: the cache's capacity-strided view, a
    // hand-built slice of a wider buffer, and a head slice with a non-zero data offset.
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const ta = std.testing.allocator;
    const ratio: c_int = 4;
    var prng = std.Random.DefaultPrng.init(0xBF16_C0DE);
    const rnd = prng.random();
    const scale: f32 = 1.0 / 16.0;
    defer qsa_attn_dense_override = null;
    qsa_attn_dense_override = null;

    const cases = [_]struct { s: c_int, kv: c_int, kb: c_int, hq: c_int, hkv: c_int }{
        // Decode width, as batched steps serve it (floor 1): NSPLIT at its ceiling, most splits empty.
        .{ .s = 1, .kv = 9000, .kb = 512, .hq = 24, .hkv = 2 },
        .{ .s = 1, .kv = 40000, .kb = 512, .hq = 24, .hkv = 2 },
        .{ .s = 2, .kv = 2100, .kb = 512, .hq = 24, .hkv = 2 },
        .{ .s = 4, .kv = 2100, .kb = 512, .hq = 24, .hkv = 2 },
        .{ .s = 6, .kv = 9000, .kb = 512, .hq = 24, .hkv = 2 },
        .{ .s = 15, .kv = 9000, .kb = 512, .hq = 24, .hkv = 2 },
        .{ .s = 4, .kv = 32768, .kb = 512, .hq = 24, .hkv = 2 },
        .{ .s = 15, .kv = 32768, .kb = 512, .hq = 24, .hkv = 2 },
        .{ .s = 2, .kv = 40000, .kb = 512, .hq = 24, .hkv = 2 },
        .{ .s = 6, .kv = 40000, .kb = 512, .hq = 24, .hkv = 2 },
        // Tiles far below NSPLIT: most splits are empty.
        .{ .s = 15, .kv = 1024, .kb = 512, .hq = 24, .hkv = 2 },
        // One kv head.
        .{ .s = 6, .kv = 9000, .kb = 128, .hq = 12, .hkv = 1 },
    };

    for (cases) |c| {
        const q = try attn256RandBf16(rnd, &[_]c_int{ 1, c.hq, c.s, 256 }, s);
        defer _ = mlx.mlx_array_free(q);
        // One buffer, two extra kv heads and 256 extra rows: every view below slices it.
        const wide_shape = [_]c_int{ 1, c.hkv + 2, c.kv + 256, 256 };
        const k_wide = try testRandWeightBf16(rnd, &wide_shape, s);
        defer _ = mlx.mlx_array_free(k_wide);
        const v_wide = try testRandWeightBf16(rnd, &wide_shape, s);
        defer _ = mlx.mlx_array_free(v_wide);
        const st = [_]c_int{ 1, 1, 1, 1 };
        // Head slice at offset 1 and a kv slice of the wider row axis: strided, offset view.
        var k_view = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_view);
        var v_view = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(v_view);
        try mlx.check(mlx.mlx_slice(&k_view, k_wide, &[_]c_int{ 0, 1, 0, 0 }, 4, &[_]c_int{ 1, 1 + c.hkv, c.kv, 256 }, 4, &st, 4, s));
        try mlx.check(mlx.mlx_slice(&v_view, v_wide, &[_]c_int{ 0, 1, 0, 0 }, 4, &[_]c_int{ 1, 1 + c.hkv, c.kv, 256 }, 4, &st, 4, s));
        var k_c = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_c);
        var v_c = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(v_c);
        try mlx.check(mlx.mlx_contiguous(&k_c, k_view, false, s));
        try mlx.check(mlx.mlx_contiguous(&v_c, v_view, false, s));
        try mlx.check(mlx.mlx_array_eval(k_c));
        try mlx.check(mlx.mlx_array_eval(v_c));

        const blocks_host = try qsaVerifyBlocksHost(ta, rnd, c.s, c.kv, c.kb, ratio);
        defer ta.free(blocks_host);
        const blocks = mlx.mlx_array_new_data(blocks_host.ptr, &[_]c_int{ 1, c.s, c.kb }, 3, .int32);
        defer _ = mlx.mlx_array_free(blocks);
        const mask = try qsaMaskFromBlocks(s, blocks, c.kv, ratio);
        defer _ = mlx.mlx_array_free(mask);

        const ref = try attn256Reference(q, k_c, v_c, scale, "array", mask, s);
        defer _ = mlx.mlx_array_free(ref);
        const bar = try attn256UlpBar(ref, s);

        // Contiguous input: the parity bar against the masked reference.
        var cview = DenseKVView{ .k = k_c, .v = v_c, .owned = false };
        const got_c = (try qsaSparseAttnFloor(s, q, (&cview)[0..1], &.{blocks}, ratio, scale, 1)) orelse return error.SparseAttnDeclined;
        defer _ = mlx.mlx_array_free(got_c);
        const dd = try attn256MaxDiff(got_c, ref, s);
        const dc = try attn256Cosine(got_c, ref, s);
        std.debug.print("[qsa-attn-dense] S={d} kv={d} kb={d} gqa={d}: max diff {d:.6} cos {d:.7} (bar {d:.6})\n", .{ c.s, c.kv, c.kb, @divExact(c.hq, c.hkv), dd, dc, bar });
        try std.testing.expect(dc > 0.99999);
        try std.testing.expect(dd <= bar);

        // Strided, offset view of the same values: bit-identical to the contiguous input.
        var sview = DenseKVView{ .k = k_view, .v = v_view, .owned = false };
        const got_s = (try qsaSparseAttnFloor(s, q, (&sview)[0..1], &.{blocks}, ratio, scale, 1)) orelse return error.SparseAttnDeclined;
        defer _ = mlx.mlx_array_free(got_s);
        try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(got_s, got_c, s));

        // The real dense cache, filled in two appends.
        var cache = try KVCache.init(ta, 1);
        defer cache.deinit();
        var view = try qsaAttnCacheFixture(ta, s, k_c, v_c, c.kv, @divTrunc(c.kv, 2), kv_quant.KVQuantConfig.dense, &cache);
        defer view.deinit();
        try std.testing.expect(!view.has_quant_triple);
        try std.testing.expectEqual(c.kv, mlx.getShape(view.k)[2]);
        const got_v = (try qsaSparseAttnFloor(s, q, (&view)[0..1], &.{blocks}, ratio, scale, 1)) orelse return error.SparseAttnDeclined;
        defer _ = mlx.mlx_array_free(got_v);
        try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(got_v, got_c, s));

        // Today's dense arm (what the fused kernel replaces) agrees.
        const old = try qsaMaskArm(s, q, k_c, v_c, scale, mask);
        defer _ = mlx.mlx_array_free(old);
        try std.testing.expect((try attn256Cosine(got_c, old, s)) > 0.99999);
    }
}

test "qsa sparse attn dense: S=1, S=16 and tiny block lists decline; a non-unit innermost stride is served exactly" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const ta = std.testing.allocator;
    const ratio: c_int = 4;
    const kv: c_int = 4096;
    var prng = std.Random.DefaultPrng.init(0xDEC_BF16);
    const rnd = prng.random();
    defer qsa_attn_dense_override = null;
    qsa_attn_dense_override = null;
    const kd = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, kv, 256 }, s);
    defer _ = mlx.mlx_array_free(kd);
    const vd = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, kv, 256 }, s);
    defer _ = mlx.mlx_array_free(vd);
    var dense = DenseKVView{ .k = kd, .v = vd, .owned = false };

    for ([_]c_int{ 1, FUSED256_MIN_Q_LEN }) |sq| {
        const q = try attn256RandBf16(rnd, &[_]c_int{ 1, 24, sq, 256 }, s);
        defer _ = mlx.mlx_array_free(q);
        const bh = try qsaVerifyBlocksHost(ta, rnd, sq, kv, 64, ratio);
        defer ta.free(bh);
        const bl = mlx.mlx_array_new_data(bh.ptr, &[_]c_int{ 1, sq, 64 }, 3, .int32);
        defer _ = mlx.mlx_array_free(bl);
        try std.testing.expect((try qsaSparseAttn(s, q, &dense, bl, ratio, 1.0)) == null);
    }

    const q6 = try attn256RandBf16(rnd, &[_]c_int{ 1, 24, 6, 256 }, s);
    defer _ = mlx.mlx_array_free(q6);
    const bh6 = try qsaVerifyBlocksHost(ta, rnd, 6, kv, 64, ratio);
    defer ta.free(bh6);
    const bl6 = mlx.mlx_array_new_data(bh6.ptr, &[_]c_int{ 1, 6, 64 }, 3, .int32);
    defer _ = mlx.mlx_array_free(bl6);
    // [1, 2, 256, kv] transposed to [1, 2, kv, 256]: the innermost stride is kv, not 1.
    const kt_src = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, 256, kv }, s);
    defer _ = mlx.mlx_array_free(kt_src);
    var kt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kt);
    try mlx.check(mlx.mlx_transpose_axes(&kt, kt_src, &[_]c_int{ 0, 1, 3, 2 }, 4, s));
    // A lazy view reports row-contiguous strides until it is evaluated.
    try mlx.check(mlx.mlx_array_eval(kt));
    try std.testing.expect(mlx.mlx_array_strides(kt)[3] != 1);
    // The kernel sees the real strides and takes element loads: same answer as a copy.
    var kt_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kt_c);
    try mlx.check(mlx.mlx_contiguous(&kt_c, kt, false, s));
    var transposed = DenseKVView{ .k = kt, .v = vd, .owned = false };
    var copied = DenseKVView{ .k = kt_c, .v = vd, .owned = false };
    const got_t = (try qsaSparseAttn(s, q6, &transposed, bl6, ratio, 1.0)) orelse return error.SparseAttnDeclined;
    defer _ = mlx.mlx_array_free(got_t);
    const got_c = (try qsaSparseAttn(s, q6, &copied, bl6, ratio, 1.0)) orelse return error.SparseAttnDeclined;
    defer _ = mlx.mlx_array_free(got_c);
    try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(got_t, got_c, s));

    // Blocks under 8 elements bind as `constant` in MLX and would not compile: declined.
    const q2 = try attn256RandBf16(rnd, &[_]c_int{ 1, 24, 2, 256 }, s);
    defer _ = mlx.mlx_array_free(q2);
    const bh2 = try qsaVerifyBlocksHost(ta, rnd, 2, kv, 3, ratio);
    defer ta.free(bh2);
    const bl2 = mlx.mlx_array_new_data(bh2.ptr, &[_]c_int{ 1, 2, 3 }, 3, .int32);
    defer _ = mlx.mlx_array_free(bl2);
    try std.testing.expect((try qsaSparseAttn(s, q2, &dense, bl2, ratio, 1.0)) == null);
    var qcache = try KVCache.initWithConfig(ta, 1, kv_quant.KVQuantConfig.affine(8));
    defer qcache.deinit();
    var qview = try qsaAttnCacheFixture(ta, s, kd, vd, kv, @divTrunc(kv, 2), kv_quant.KVQuantConfig.affine(8), &qcache);
    defer qview.deinit();
    try std.testing.expect((try qsaSparseAttn(s, q2, &qview, bl2, ratio, 1.0)) == null);
}

test "qsa sparse attn dense: a last-axis slice with an unaligned data offset reads exactly (no uint4 fault)" {
    // `[1, H, T, 264]` sliced to `[4, 260)` (8-byte offset) and `[3, 259)` (2-byte offset): a
    // 256-wide view whose strides look aligned but whose base is not 16-byte aligned. The
    // host cannot see the offset, so the kernel checks the bound pointer and falls back to
    // element loads. Lazy and evaluated views, K and V both offset.
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const ta = std.testing.allocator;
    const ratio: c_int = 4;
    const kv: c_int = 9000;
    const seq: c_int = 6;
    const kb: c_int = 512;
    var prng = std.Random.DefaultPrng.init(0x0FF_5E7);
    const rnd = prng.random();
    const scale: f32 = 1.0 / 16.0;
    defer qsa_attn_dense_override = null;
    qsa_attn_dense_override = null;
    // Scope to the stock dense split-K kernel (whose unaligned-offset path this test pins):
    // `msv_qsa_nax_split` declines unaligned slices and takes the aligned contiguous copy.
    const prev_nax = qsa_gather.qsa_nax_override;
    qsa_gather.qsa_nax_override = false;
    defer qsa_gather.qsa_nax_override = prev_nax;

    const q = try attn256RandBf16(rnd, &[_]c_int{ 1, 24, seq, 256 }, s);
    defer _ = mlx.mlx_array_free(q);
    const k_pad = try testRandWeightBf16(rnd, &[_]c_int{ 1, 2, kv, 264 }, s);
    defer _ = mlx.mlx_array_free(k_pad);
    const v_pad = try testRandWeightBf16(rnd, &[_]c_int{ 1, 2, kv, 264 }, s);
    defer _ = mlx.mlx_array_free(v_pad);
    try mlx.check(mlx.mlx_array_eval(k_pad));
    try mlx.check(mlx.mlx_array_eval(v_pad));
    const bh = try qsaVerifyBlocksHost(ta, rnd, seq, kv, kb, ratio);
    defer ta.free(bh);
    const blocks = mlx.mlx_array_new_data(bh.ptr, &[_]c_int{ 1, seq, kb }, 3, .int32);
    defer _ = mlx.mlx_array_free(blocks);
    const mask = try qsaMaskFromBlocks(s, blocks, kv, ratio);
    defer _ = mlx.mlx_array_free(mask);
    const st = [_]c_int{ 1, 1, 1, 1 };

    for ([_]c_int{ 4, 3 }) |lo| {
        for ([_]bool{ false, true }) |evaluated| {
            var k_off = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(k_off);
            var v_off = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(v_off);
            try mlx.check(mlx.mlx_slice(&k_off, k_pad, &[_]c_int{ 0, 0, 0, lo }, 4, &[_]c_int{ 1, 2, kv, lo + 256 }, 4, &st, 4, s));
            try mlx.check(mlx.mlx_slice(&v_off, v_pad, &[_]c_int{ 0, 0, 0, lo }, 4, &[_]c_int{ 1, 2, kv, lo + 256 }, 4, &st, 4, s));
            if (evaluated) {
                try mlx.check(mlx.mlx_array_eval(k_off));
                try mlx.check(mlx.mlx_array_eval(v_off));
                try std.testing.expectEqual(@as(usize, 264), mlx.mlx_array_strides(k_off)[2]);
            }
            var k_c = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(k_c);
            var v_c = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(v_c);
            try mlx.check(mlx.mlx_contiguous(&k_c, k_off, false, s));
            try mlx.check(mlx.mlx_contiguous(&v_c, v_off, false, s));

            var oview = DenseKVView{ .k = k_off, .v = v_off, .owned = false };
            var cview = DenseKVView{ .k = k_c, .v = v_c, .owned = false };
            const got_o = (try qsaSparseAttn(s, q, &oview, blocks, ratio, scale)) orelse return error.SparseAttnDeclined;
            defer _ = mlx.mlx_array_free(got_o);
            const got_c = (try qsaSparseAttn(s, q, &cview, blocks, ratio, scale)) orelse return error.SparseAttnDeclined;
            defer _ = mlx.mlx_array_free(got_c);
            const ref = try attn256Reference(q, k_c, v_c, scale, "array", mask, s);
            defer _ = mlx.mlx_array_free(ref);
            const d = try attn256MaxDiff(got_o, ref, s);
            const bar = try attn256UlpBar(ref, s);
            std.debug.print("[qsa-attn-dense] offset slice [{d},{d}) evaluated={}: vs copy {d:.6}, vs ref {d:.6} (bar {d:.6})\n", .{ lo, lo + 256, evaluated, try attn256MaxDiff(got_o, got_c, s), d, bar });
            try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(got_o, got_c, s));
            try std.testing.expect(d <= bar);
        }
    }
}

test "qsa sparse attn dense: one fused dispatch replaces the mask arm's op chain (12 layers, bf16 KV)" {
    // Today a dense cache at kv <= 32768 builds the [S, kv] mask once per forward and then runs
    // the split masked sdpa on every layer. Twelve calls stand in for the full-attention layers.
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const ta = std.testing.allocator;
    const ratio: c_int = 4;
    const kv: c_int = 20000;
    const seq: c_int = 6;
    const kb: c_int = 512;
    var prng = std.Random.DefaultPrng.init(0x0F5_BF16);
    const rnd = prng.random();
    defer qsa_attn_dense_override = null;
    qsa_attn_dense_override = null;

    const q = try attn256RandBf16(rnd, &[_]c_int{ 1, 24, seq, 256 }, s);
    defer _ = mlx.mlx_array_free(q);
    const kd = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, kv, 256 }, s);
    defer _ = mlx.mlx_array_free(kd);
    const vd = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, kv, 256 }, s);
    defer _ = mlx.mlx_array_free(vd);
    const bh = try qsaVerifyBlocksHost(ta, rnd, seq, kv, kb, ratio);
    defer ta.free(bh);
    const blocks = mlx.mlx_array_new_data(bh.ptr, &[_]c_int{ 1, seq, kb }, 3, .int32);
    defer _ = mlx.mlx_array_free(blocks);
    const scale: f32 = 1.0 / 16.0;
    var view = DenseKVView{ .k = kd, .v = vd, .owned = false };

    // Warm both arms first: the first call builds its cached config.
    {
        const m = try qsaMaskFromBlocks(s, blocks, kv, ratio);
        defer _ = mlx.mlx_array_free(m);
        const w = try qsaMaskArm(s, q, kd, vd, scale, m);
        _ = mlx.mlx_array_free(w);
    }
    if (try qsaSparseAttn(s, q, &view, blocks, ratio, scale)) |w| _ = mlx.mlx_array_free(w);

    const before_m = mlx.op_count.load(.monotonic);
    {
        const m = try qsaMaskFromBlocks(s, blocks, kv, ratio);
        defer _ = mlx.mlx_array_free(m);
        for (0..12) |_| {
            const o = try qsaMaskArm(s, q, kd, vd, scale, m);
            _ = mlx.mlx_array_free(o);
        }
    }
    const mask_ops = mlx.op_count.load(.monotonic) - before_m;

    const before_k = mlx.op_count.load(.monotonic);
    for (0..12) |_| {
        const o = (try qsaSparseAttn(s, q, &view, blocks, ratio, scale)) orelse return error.SparseAttnDeclined;
        _ = mlx.mlx_array_free(o);
    }
    const kernel_ops = mlx.op_count.load(.monotonic) - before_k;

    std.debug.print("[qsa-attn-dense] 12 layers S={d} kv={d}: kernel {d} ops, mask arm {d} ops (saved {d})\n", .{ seq, kv, kernel_ops, mask_ops, mask_ops -| kernel_ops });
    try std.testing.expect(mask_ops > kernel_ops);
    try std.testing.expect(mask_ops - kernel_ops >= 60);
}

test "qsa sparse attn: the quantized kernel source is pinned" {
    // A change to these bytes owes an old-vs-new bit-identity run of the split outputs (pacc, pml).
    try std.testing.expectEqual(@as(usize, 8886), QSA_ATTN_Q_SOURCE.len);
    try std.testing.expectEqual(@as(u32, 2181800867), std.hash.Crc32.hash(QSA_ATTN_Q_SOURCE));
    try std.testing.expectEqual(@as(u32, 3647604178), std.hash.Crc32.hash(QSA_ATTN_MERGE_SOURCE));
}

test "qsa sparse attn: the width gate, the kill switch and the quant preconditions all decline cleanly" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const ta = std.testing.allocator;
    const ratio: c_int = 4;
    const kv: c_int = 4096;
    var prng = std.Random.DefaultPrng.init(0xDEC_11E);
    const rnd = prng.random();
    const kd = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, kv, 256 }, s);
    defer _ = mlx.mlx_array_free(kd);
    const vd = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, kv, 256 }, s);
    defer _ = mlx.mlx_array_free(vd);
    // The width gate and the kill switch are only observable on a cache the kernel would serve.
    const qcfg = kv_quant.KVQuantConfig.affine(8);
    var qcache = try KVCache.initWithConfig(ta, 1, qcfg);
    defer qcache.deinit();
    var dv = try qsaAttnCacheFixture(ta, s, kd, vd, kv, @divTrunc(kv, 2), qcfg, &qcache);
    defer dv.deinit();
    try std.testing.expect(dv.has_quant_triple);

    const H = struct {
        fn blocksFor(alloc: std.mem.Allocator, r: std.Random, seq: c_int, kvv: c_int, kb: c_int, rat: c_int) ![]i32 {
            return qsaVerifyBlocksHost(alloc, r, seq, kvv, kb, rat);
        }
    };

    {
        const q1 = try attn256RandBf16(rnd, &[_]c_int{ 1, 24, 1, 256 }, s);
        defer _ = mlx.mlx_array_free(q1);
        const b1 = try H.blocksFor(ta, rnd, 1, kv, 64, ratio);
        defer ta.free(b1);
        const bl1 = mlx.mlx_array_new_data(b1.ptr, &[_]c_int{ 1, 1, 64 }, 3, .int32);
        defer _ = mlx.mlx_array_free(bl1);
        try std.testing.expect((try qsaSparseAttn(s, q1, &dv, bl1, ratio, 1.0)) == null);
    }
    {
        const q16 = try attn256RandBf16(rnd, &[_]c_int{ 1, 24, FUSED256_MIN_Q_LEN, 256 }, s);
        defer _ = mlx.mlx_array_free(q16);
        const b16 = try H.blocksFor(ta, rnd, FUSED256_MIN_Q_LEN, kv, 64, ratio);
        defer ta.free(b16);
        const bl16 = mlx.mlx_array_new_data(b16.ptr, &[_]c_int{ 1, FUSED256_MIN_Q_LEN, 64 }, 3, .int32);
        defer _ = mlx.mlx_array_free(bl16);
        try std.testing.expect((try qsaSparseAttn(s, q16, &dv, bl16, ratio, 1.0)) == null);
    }
    {
        const q6 = try attn256RandBf16(rnd, &[_]c_int{ 1, 24, 6, 256 }, s);
        defer _ = mlx.mlx_array_free(q6);
        const b6 = try H.blocksFor(ta, rnd, 6, kv, 64, ratio);
        defer ta.free(b6);
        const bl6 = mlx.mlx_array_new_data(b6.ptr, &[_]c_int{ 1, 6, 64 }, 3, .int32);
        defer _ = mlx.mlx_array_free(bl6);
        const ok = (try qsaSparseAttn(s, q6, &dv, bl6, ratio, 1.0)) orelse return error.SparseAttnDeclined;
        _ = mlx.mlx_array_free(ok);
        {
            transformer.qsa_attn_kernel_override = false;
            defer transformer.qsa_attn_kernel_override = null;
            try std.testing.expect((try qsaSparseAttn(s, q6, &dv, bl6, ratio, 1.0)) == null);
        }
        // The same width on a dense cache is served by the bf16 variant, and its own kill
        // switch declines it without touching the quantized arm.
        var dense_view = DenseKVView{ .k = kd, .v = vd, .owned = false };
        try std.testing.expect(!dense_view.has_quant_triple);
        const dense_ok = (try qsaSparseAttn(s, q6, &dense_view, bl6, ratio, 1.0)) orelse return error.SparseAttnDeclined;
        _ = mlx.mlx_array_free(dense_ok);
        {
            qsa_attn_dense_override = false;
            defer qsa_attn_dense_override = null;
            try std.testing.expect((try qsaSparseAttn(s, q6, &dense_view, bl6, ratio, 1.0)) == null);
            const still_q = (try qsaSparseAttn(s, q6, &dv, bl6, ratio, 1.0)) orelse return error.SparseAttnDeclined;
            _ = mlx.mlx_array_free(still_q);
        }
    }
    // A dense cache past the union gather's dense floor: the fused kernel serves it, and
    // `qsaVerifyGatherAttn` (its fallback) still serves when called directly.
    {
        const big_kv: c_int = QSA_VERIFY_GATHER_MIN_KV_DENSE + 4000;
        const kbig = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, big_kv, 256 }, s);
        defer _ = mlx.mlx_array_free(kbig);
        const vbig = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, big_kv, 256 }, s);
        defer _ = mlx.mlx_array_free(vbig);
        const q4 = try attn256RandBf16(rnd, &[_]c_int{ 1, 24, 4, 256 }, s);
        defer _ = mlx.mlx_array_free(q4);
        const b4 = try H.blocksFor(ta, rnd, 4, big_kv, 128, ratio);
        defer ta.free(b4);
        const bl4 = mlx.mlx_array_new_data(b4.ptr, &[_]c_int{ 1, 4, 128 }, 3, .int32);
        defer _ = mlx.mlx_array_free(bl4);
        var big_dense = DenseKVView{ .k = kbig, .v = vbig, .owned = false };
        const via_fused = (try qsaSparseAttn(s, q4, &big_dense, bl4, ratio, 1.0)) orelse return error.SparseAttnDeclined;
        _ = mlx.mlx_array_free(via_fused);
        const via_gather = (try qsaVerifyGatherAttn(s, q4, &big_dense, bl4, ratio, 1.0)) orelse return error.VerifyGatherDeclined;
        _ = mlx.mlx_array_free(via_gather);
    }
}

test "qsa sparse attn: the config key is kv- and kb-INDEPENDENT (one build per width)" {
    // Nothing in the config reads kv or kb (the kernel takes them at runtime), and kv grows
    // every decode round: same width, any kv, any kb => exactly one build.
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const ta = std.testing.allocator;
    const ratio: c_int = 4;
    var prng = std.Random.DefaultPrng.init(0xC0F_9E15);
    const rnd = prng.random();

    const Run = struct {
        fn once(st: mlx.mlx_stream, alloc: std.mem.Allocator, r: std.Random, seq: c_int, kv: c_int, kb: c_int) !void {
            const q = try attn256RandBf16(r, &[_]c_int{ 1, 24, seq, 256 }, st);
            defer _ = mlx.mlx_array_free(q);
            const kd = try attn256RandBf16(r, &[_]c_int{ 1, 2, kv, 256 }, st);
            defer _ = mlx.mlx_array_free(kd);
            const vd = try attn256RandBf16(r, &[_]c_int{ 1, 2, kv, 256 }, st);
            defer _ = mlx.mlx_array_free(vd);
            const bh = try qsaVerifyBlocksHost(alloc, r, seq, kv, kb, 4);
            defer alloc.free(bh);
            const bl = mlx.mlx_array_new_data(bh.ptr, &[_]c_int{ 1, seq, kb }, 3, .int32);
            defer _ = mlx.mlx_array_free(bl);
            var cache = try KVCache.initWithConfig(alloc, 1, kv_quant.KVQuantConfig.affine(8));
            defer cache.deinit();
            var view = try qsaAttnCacheFixture(alloc, st, kd, vd, kv, @divTrunc(kv, 2), kv_quant.KVQuantConfig.affine(8), &cache);
            defer view.deinit();
            const o = (try qsaSparseAttn(st, q, &view, bl, 4, 1.0)) orelse return error.SparseAttnDeclined;
            defer _ = mlx.mlx_array_free(o);
            try mlx.check(mlx.mlx_array_eval(o));
        }
    };
    _ = ratio;

    // Normalize first: one global cache shared with every other test in the file.
    try Run.once(s, ta, rnd, 6, 4096, 64);
    const base = qsaAttnCfgBuilds();
    for (0..3) |_| try Run.once(s, ta, rnd, 6, 4096, 64);
    try std.testing.expectEqual(base, qsaAttnCfgBuilds());
    // A growing kv at a fixed width is the served decode round.
    try Run.once(s, ta, rnd, 6, 8192, 64);
    try Run.once(s, ta, rnd, 6, 12288, 64);
    try Run.once(s, ta, rnd, 6, 20000, 64);
    try std.testing.expectEqual(base, qsaAttnCfgBuilds());
    try Run.once(s, ta, rnd, 6, 20000, 128);
    try std.testing.expectEqual(base, qsaAttnCfgBuilds());
    // A new width is a new grid, new output shapes and a new NSPLIT.
    try Run.once(s, ta, rnd, 7, 4096, 64);
    try std.testing.expectEqual(base + 1, qsaAttnCfgBuilds());
    // Coming back to a width already built is free (the LRU).
    try Run.once(s, ta, rnd, 6, 4096, 64);
    try std.testing.expectEqual(base + 1, qsaAttnCfgBuilds());
    try Run.once(s, ta, rnd, 3, 4096, 64);
    const after_three = qsaAttnCfgBuilds();
    for (0..3) |_| {
        try Run.once(s, ta, rnd, 6, 4096, 64);
        try Run.once(s, ta, rnd, 7, 4096, 64);
        try Run.once(s, ta, rnd, 3, 4096, 64);
    }
    try std.testing.expectEqual(after_three, qsaAttnCfgBuilds());
    // Past SLOTS distinct widths the LRU evicts.
    try std.testing.expect(@TypeOf(qsa_attn_cfgs).SLOTS == 4);
}

test "qsa sparse attn: lazy transposed q_rope and strided blocks match contiguous reference" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const ta = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x5A12_1403);
    const rnd = prng.random();
    const seq: c_int = 6;
    const kv: c_int = 4096;
    const kb: c_int = 64;
    const ratio: c_int = 4;
    const scale: f32 = 1.0 / 16.0;

    const q_src = try attn256RandBf16(rnd, &[_]c_int{ 1, 24, 256, seq }, s);
    defer _ = mlx.mlx_array_free(q_src);
    var q_lazy = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_lazy);
    try mlx.check(mlx.mlx_transpose_axes(&q_lazy, q_src, &[_]c_int{ 0, 1, 3, 2 }, 4, s));

    const kd = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, kv, 256 }, s);
    defer _ = mlx.mlx_array_free(kd);
    const vd = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, kv, 256 }, s);
    defer _ = mlx.mlx_array_free(vd);
    var dense = DenseKVView{ .k = kd, .v = vd, .owned = false };

    const bh = try qsaVerifyBlocksHost(ta, rnd, seq, kv, kb, ratio);
    defer ta.free(bh);
    const bl_orig = mlx.mlx_array_new_data(bh.ptr, &[_]c_int{ 1, seq, kb }, 3, .int32);
    defer _ = mlx.mlx_array_free(bl_orig);
    var zeros = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(zeros);
    try mlx.check(mlx.mlx_zeros(&zeros, &[_]c_int{ 1, seq, kb }, 3, .int32, s));
    var b_double = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b_double);
    const pair = [_]mlx.mlx_array{ bl_orig, zeros };
    const pv = mlx.mlx_vector_array_new_data(&pair, 2);
    defer _ = mlx.mlx_vector_array_free(pv);
    try mlx.check(mlx.mlx_stack_axis(&b_double, pv, 3, s));
    var b_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b_flat);
    try mlx.check(mlx.mlx_reshape(&b_flat, b_double, &[_]c_int{ 1, seq, kb * 2 }, 3, s));
    var b_lazy = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b_lazy);
    try mlx.check(mlx.mlx_slice(&b_lazy, b_flat, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, seq, kb * 2 }, 3, &[_]c_int{ 1, 1, 2 }, 3, s));

    const got = (try qsaSparseAttn(s, q_lazy, &dense, b_lazy, ratio, scale)) orelse return error.SparseAttnDeclined;
    defer _ = mlx.mlx_array_free(got);
    var q_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_c);
    try mlx.check(mlx.mlx_contiguous(&q_c, q_lazy, false, s));
    const want = (try qsaSparseAttn(s, q_c, &dense, bl_orig, ratio, scale)) orelse return error.SparseAttnDeclined;
    defer _ = mlx.mlx_array_free(want);
    try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(got, want, s));
}

test "qsaSlotAttnWithPlace: scratch_active placed draft arm matches cache-append arm across 3 draft steps" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0x1654_D4AF);
    const rnd = prng.random();
    const hq: c_int = 16;
    const hk: c_int = 2;
    const hd: c_int = 256;
    const ratio: c_int = 4;
    const kb: c_int = 16;
    const live_end: c_int = 100;
    const dead_end: c_int = 104;
    const scale: f32 = 1.0 / @sqrt(@as(f32, hd));

    const k_base = try attn256RandBf16(rnd, &[_]c_int{ 1, hk, dead_end, hd }, s);
    defer _ = mlx.mlx_array_free(k_base);
    const v_base = try attn256RandBf16(rnd, &[_]c_int{ 1, hk, dead_end, hd }, s);
    defer _ = mlx.mlx_array_free(v_base);

    var blk_host: [16]i32 = undefined;
    for (0..16) |i| blk_host[i] = @intCast(i);
    const blocks = mlx.mlx_array_new_data(&blk_host, &[_]c_int{ 1, 1, kb }, 3, .int32);
    defer _ = mlx.mlx_array_free(blocks);

    var draft_k = mlx.mlx_array{ .ctx = null };
    var draft_v = mlx.mlx_array{ .ctx = null };
    defer if (draft_k.ctx != null) {
        _ = mlx.mlx_array_free(draft_k);
    };
    defer if (draft_v.ctx != null) {
        _ = mlx.mlx_array_free(draft_v);
    };
    var app_k = mlx.mlx_array_new();
    var app_v = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(app_k);
    defer _ = mlx.mlx_array_free(app_v);
    try mlx.check(mlx.mlx_array_set(&app_k, k_base));
    try mlx.check(mlx.mlx_array_set(&app_v, v_base));

    for (0..3) |step| {
        const q = try attn256RandBf16(rnd, &[_]c_int{ 1, hq, 1, hd }, s);
        defer _ = mlx.mlx_array_free(q);
        const k_new = try attn256RandBf16(rnd, &[_]c_int{ 1, hk, 1, hd }, s);
        defer _ = mlx.mlx_array_free(k_new);
        const v_new = try attn256RandBf16(rnd, &[_]c_int{ 1, hk, 1, hd }, s);
        defer _ = mlx.mlx_array_free(v_new);

        if (step == 0) {
            draft_k = mlx.mlx_array_new();
            draft_v = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&draft_k, k_new));
            try mlx.check(mlx.mlx_array_set(&draft_v, v_new));
        } else {
            const kp = [_]mlx.mlx_array{ draft_k, k_new };
            const kv = mlx.mlx_vector_array_new_data(&kp, 2);
            defer _ = mlx.mlx_vector_array_free(kv);
            var kc = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_concatenate_axis(&kc, kv, 2, s));
            _ = mlx.mlx_array_free(draft_k);
            draft_k = kc;

            const vp = [_]mlx.mlx_array{ draft_v, v_new };
            const vv = mlx.mlx_vector_array_new_data(&vp, 2);
            defer _ = mlx.mlx_vector_array_free(vv);
            var vc = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_concatenate_axis(&vc, vv, 2, s));
            _ = mlx.mlx_array_free(draft_v);
            draft_v = vc;
        }
        {
            const kp = [_]mlx.mlx_array{ app_k, k_new };
            const kv = mlx.mlx_vector_array_new_data(&kp, 2);
            defer _ = mlx.mlx_vector_array_free(kv);
            var kc = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_concatenate_axis(&kc, kv, 2, s));
            _ = mlx.mlx_array_free(app_k);
            app_k = kc;

            const vp = [_]mlx.mlx_array{ app_v, v_new };
            const vv = mlx.mlx_vector_array_new_data(&vp, 2);
            defer _ = mlx.mlx_vector_array_free(vv);
            var vc = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_concatenate_axis(&vc, vv, 2, s));
            _ = mlx.mlx_array_free(app_v);
            app_v = vc;
        }

        const live_arr = mlx.mlx_array_new_int(live_end);
        defer _ = mlx.mlx_array_free(live_arr);
        var hp_scratch: HeadPlace = .{
            .live_end = live_arr,
            .dead_end = dead_end,
            .draft_k = draft_k,
            .draft_v = draft_v,
            .draft_len = @intCast(step + 1),
            .scratch_active = true,
        };
        var hp_append: HeadPlace = .{ .live_end = live_arr, .dead_end = dead_end, .scratch_active = false };
        const view_base: DenseKVView = .{ .k = k_base, .v = v_base, .owned = false };
        const view_app: DenseKVView = .{ .k = app_k, .v = app_v, .owned = false };
        var mask_s = mlx.mlx_array{ .ctx = null };
        var mask_a = mlx.mlx_array{ .ctx = null };
        var arms_s: arms_mod.QsaArmCounts = .{};
        var arms_a: arms_mod.QsaArmCounts = .{};
        const out_s = try qsaSlotAttnWithPlace(s, q, &view_base, blocks, &mask_s, &arms_s, 1, ratio, scale, &hp_scratch);
        defer _ = mlx.mlx_array_free(out_s.out);
        const out_a = try qsaSlotAttnWithPlace(s, q, &view_app, blocks, &mask_a, &arms_a, 1, ratio, scale, &hp_append);
        defer _ = mlx.mlx_array_free(out_a.out);
        try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(out_s.out, out_a.out, s));
    }
}

test "qsaSparseAttn & qsaDecodeSym8: sym8gs16 split-K (S=1,2,6,15) and solo/placed S=1 match F32 ref at Hq=16 and Hq=24" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const ta = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x5A8_5917);
    const rnd = prng.random();
    const ratio: c_int = 4;
    const kb: c_int = 64;
    const kv: c_int = 515;
    const scale: f32 = 1.0 / 16.0;
    const qcfg = kv_quant.KVQuantConfig.symI8();

    const k_dense = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, kv, 256 }, s);
    defer _ = mlx.mlx_array_free(k_dense);
    const v_dense = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, kv, 256 }, s);
    defer _ = mlx.mlx_array_free(v_dense);
    var cache = try KVCache.initWithConfig(ta, 1, qcfg);
    defer cache.deinit();
    var view = try qsaAttnCacheFixture(ta, s, k_dense, v_dense, kv, 256, qcfg, &cache);
    defer view.deinit();
    try std.testing.expect(view.isSym8());
    try std.testing.expect(!view.has_quant_triple);
    try std.testing.expect(view.kv_cap > kv);

    const k_dq = try kv_quant.dequantizeSymI8(s, view.k_triple_q, view.k_triple_scales, 16, .bfloat16);
    defer _ = mlx.mlx_array_free(k_dq);
    const v_dq = try kv_quant.dequantizeSymI8(s, view.v_triple_q, view.v_triple_scales, 16, .bfloat16);
    defer _ = mlx.mlx_array_free(v_dq);

    for ([_]c_int{ 16, 24 }) |hq| {
        for ([_]c_int{ 1, 2, 6, 15 }) |seq_len| {
            const q = try attn256RandBf16(rnd, &[_]c_int{ 1, hq, seq_len, 256 }, s);
            defer _ = mlx.mlx_array_free(q);
            const bh = try qsaVerifyBlocksHost(ta, rnd, seq_len, kv, kb, ratio);
            defer ta.free(bh);
            const blocks = mlx.mlx_array_new_data(bh.ptr, &[_]c_int{ 1, seq_len, kb }, 3, .int32);
            defer _ = mlx.mlx_array_free(blocks);
            const mask = try qsaMaskFromBlocks(s, blocks, kv, ratio);
            defer _ = mlx.mlx_array_free(mask);
            const ref = try attn256Reference(q, k_dq, v_dq, scale, "array", mask, s);
            defer _ = mlx.mlx_array_free(ref);

            const got = (try qsaSparseAttnFloor(s, q, (&view)[0..1], (&blocks)[0..1], ratio, scale, 1)) orelse return error.SparseAttnDeclined;
            defer _ = mlx.mlx_array_free(got);
            try std.testing.expect((try attn256MaxDiff(got, ref, s)) < 0.015);
            try std.testing.expect((try attn256Cosine(got, ref, s)) > 0.9999);

            if (seq_len == 1) {
                const dec_out = (try qsaDecodeSym8(s, q, &view, blocks, ratio, scale, null, 0, 0)) orelse return error.DecodeSym8Declined;
                defer _ = mlx.mlx_array_free(dec_out);
                try std.testing.expect((try attn256MaxDiff(dec_out, ref, s)) < 0.015);
                try std.testing.expect((try attn256Cosine(dec_out, ref, s)) > 0.9999);
            }
        }
    }

    // Strict group_size == 16 guard declines cleanly.
    var bad_view = view;
    bad_view.group_size = 64;
    const q1 = try attn256RandBf16(rnd, &[_]c_int{ 1, 16, 1, 256 }, s);
    defer _ = mlx.mlx_array_free(q1);
    const bh1 = try qsaVerifyBlocksHost(ta, rnd, 1, kv, kb, ratio);
    defer ta.free(bh1);
    const blk1 = mlx.mlx_array_new_data(bh1.ptr, &[_]c_int{ 1, 1, kb }, 3, .int32);
    defer _ = mlx.mlx_array_free(blk1);
    try std.testing.expect((try qsaSparseAttnFloor(s, q1, (&bad_view)[0..1], (&blk1)[0..1], ratio, scale, 1)) == null);
    try std.testing.expect((try qsaDecodeSym8(s, q1, &bad_view, blk1, ratio, scale, null, 0, 0)) == null);

    // Placed MTP-head S=1 decode excludes dead rows [live_end, dead_end).
    const live_end: c_int = kv - 8;
    const dead_end: c_int = kv - 3;
    const le_arr = mlx.mlx_array_new_int(live_end);
    defer _ = mlx.mlx_array_free(le_arr);
    const bh_p = try qsaVerifyBlocksHost(ta, rnd, 1, live_end, kb, ratio);
    defer ta.free(bh_p);
    const blk_p = mlx.mlx_array_new_data(bh_p.ptr, &[_]c_int{ 1, 1, kb }, 3, .int32);
    defer _ = mlx.mlx_array_free(blk_p);
    const placed_out = (try qsaDecodeSym8(s, q1, &view, blk_p, ratio, scale, le_arr, dead_end, 8)) orelse return error.DecodeSym8Declined;
    defer _ = mlx.mlx_array_free(placed_out);
    // Reference: mask from blocks up to live_end, then unmask live rows [dead_end, kv).
    var mask_host = try ta.alloc(bool, @intCast(kv));
    defer ta.free(mask_host);
    @memset(mask_host, false);
    const nb_live: usize = @intCast(@divTrunc(live_end, ratio));
    const picks: usize = @min(nb_live, @as(usize, @intCast(kb)));
    for (bh_p[0..picks]) |b| {
        if (b >= 0 and b < @as(i32, @intCast(nb_live))) {
            const base: usize = @intCast(b * ratio);
            for (0..@intCast(ratio)) |r| mask_host[base + r] = true;
        }
    }
    for (nb_live * @as(usize, @intCast(ratio))..@intCast(live_end)) |p| mask_host[p] = true;
    for (@intCast(dead_end)..@intCast(kv)) |p| mask_host[p] = true;
    const pmask = mlx.mlx_array_new_data(mask_host.ptr, &[_]c_int{ 1, 1, 1, kv }, 4, .bool_);
    defer _ = mlx.mlx_array_free(pmask);
    const pref = try attn256Reference(q1, k_dq, v_dq, scale, "array", pmask, s);
    defer _ = mlx.mlx_array_free(pref);
    try std.testing.expect((try attn256MaxDiff(placed_out, pref, s)) < 0.015);
    try std.testing.expect((try attn256Cosine(placed_out, pref, s)) > 0.9999);
}
