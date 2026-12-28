//! QSA prefill attention over the gathered blocks (`gatherQsa256`, the hd-256 kernel and its NAX twin), their
//! floors, eligibility and transient bills.

const std = @import("std");
const env = @import("../../../env.zig");
const shared = @import("../../../sdk/util/shared.zig");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const mlx = @import("../../../mlx/ffi.zig");
const kv_quant = @import("../../../engines/mlx/cache/kv_quant.zig");
const DenseKVView = @import("../../../sdk/blocks/attention/kv_view.zig").DenseKVView;
const OneShotBits = @import("../../../sdk/blocks/attention/sparse_block/one_shot.zig").OneShotBits;
const log = @import("../../../sdk/util/log.zig");
const arms = @import("arms.zig");
const transformer = @import("../../../engines/mlx/transformer.zig");
const macosProductVersion = @import("../../../mlx/device.zig").macosProductVersion;
const macosVersionAtLeast = @import("../../../mlx/device.zig").macosVersionAtLeast;
const QsaCfgCache = @import("../../../mlx/kernel_cache.zig").QsaCfgCache;
const ATTN256_KERNEL_HEADER = @import("../../../sdk/blocks/attention/attn256.zig").ATTN256_KERNEL_HEADER;
const FUSED256_MIN_Q_LEN = @import("../../../sdk/blocks/attention/attn256.zig").FUSED256_MIN_Q_LEN;
const attn256Base16Aligned = @import("../../../sdk/blocks/attention/attn256.zig").attn256Base16Aligned;
const attn256MaxDiff = @import("../../../sdk/blocks/attention/attn256.zig").attn256MaxDiff;
const attn256RandBf16 = @import("../../../sdk/blocks/attention/attn256.zig").attn256RandBf16;
const attn256Reference = @import("../../../sdk/blocks/attention/attn256.zig").attn256Reference;
const attn256SliceLastDim = @import("../../../sdk/blocks/attention/attn256.zig").attn256SliceLastDim;
const verifyQmmNaxAvailable = @import("../../../sdk/blocks/linear/verify_qmm_nax.zig").verifyQmmNaxAvailable;
const ShapeKey = @import("../../../sdk/blocks/moe/router_kernel.zig").ShapeKey;
const qwen4Standin = @import("../../../sdk/diag/standin.zig").qwen4Standin;
const qsaEngagedBit = @import("arms.zig").qsaEngagedBit;
const qsaMaskFromBlocks = @import("../../../sdk/blocks/attention/sparse_block/mask.zig").qsaMaskFromBlocks;
const qsaAttnKernelEnabled = @import("sparse_attn.zig").qsaAttnKernelEnabled;
const qsaFusedVerifyServes = @import("sparse_attn.zig").qsaFusedVerifyServes;
const qsaMaskArm = @import("../../../sdk/blocks/attention/sparse_block/mask.zig").qsaMaskArm;
const qsaProbeAllFinite = @import("../../../sdk/blocks/attention/sparse_block/probe.zig").qsaProbeAllFinite;
const qsaProbeCorruptFirst = @import("../../../sdk/blocks/attention/sparse_block/probe.zig").qsaProbeCorruptFirst;
const qsaProbeLcgBf16 = @import("../../../sdk/blocks/attention/sparse_block/probe.zig").qsaProbeLcgBf16;
const qsaProbeMaxAbsDiff = @import("../../../sdk/blocks/attention/sparse_block/probe.zig").qsaProbeMaxAbsDiff;
const qsaVerifyGatherEnabled = @import("verify_gather.zig").qsaVerifyGatherEnabled;
const qsaVerifyGatherMinKvFor = @import("verify_gather.zig").qsaVerifyGatherMinKvFor;


/// The block-gather kernel serves the qwen4_exp QSA prefill; the test seam's false
/// runs the dense [S, kv] mask arm.
pub fn qsaGatherEnabled() bool {
    return transformer.qsa_gather_override orelse true;
}

/// Below this many keys the mask arm wins: it reads at most kv rows per
/// 64-row tile, the gather reads 2051 rows per token unshared (ladder: 8k
/// -3%, 16k +4%, 32k +19%, 64k +42%).
pub const QSA_GATHER_MIN_KV_DEFAULT: c_int = 8192;

pub fn qsaGatherMinKv() c_int {
    return transformer.qsa_gather_min_kv_override orelse QSA_GATHER_MIN_KV_DEFAULT;
}

/// The prefill floor where the tensor-unit QSA kernel serves: it beats the mask arm from the
/// first sparse chunk (Flash Next, M5 Ultra, first 8192-row chunk: QSA stage 634 -> 120 ms per
/// chunk). At or below (top-512 + 1) * 4 keys every block is visible and there is nothing to skip.
pub const QSA_GATHER_MIN_KV_NAX: c_int = 2052;

/// The kv floor for prefill widths. The test override wins; otherwise the NAX floor when the
/// tensor-unit kernel serves, else the stock gather's floor.
/// Decode and verify widths keep `qsaGatherMinKv`: their gathers do not use the NAX kernel.
pub fn qsaPrefillGatherMinKv() c_int {
    if (transformer.qsa_gather_min_kv_override != null) return qsaGatherMinKv();
    if (!qsaNaxEnabled() or !qsaNaxOsOk() or !verifyQmmNaxAvailable()) return qsaGatherMinKv();
    return QSA_GATHER_MIN_KV_NAX;
}

pub const QSA_GATHER_BK_DEFAULT: c_int = 32;
pub var qsa_gather_bk_override: ?c_int = null;

/// Key tile of the gather kernel: 16 or 32.
pub fn qsaGatherBk() c_int {
    return qsa_gather_bk_override orelse QSA_GATHER_BK_DEFAULT;
}


/// Decode-width QSA gather (S==1): reuse the sorted block selection and read
/// only the selected blocks + incomplete tail instead of the full KV — O(topk)
/// per step, never O(kv). The test seam's false runs the dense bool-mask arm
/// (same selection, full-KV SDPA).
pub fn qsaDecodeGatherEnabled() bool {
    return transformer.qsa_decode_gather_override orelse true;
}

pub var qsa_batched_gather_logged: bool = false;

pub fn qsaBatchedGatherEnabled() bool {
    return transformer.qsa_batched_gather_override orelse true;
}

pub fn qsaBatchedGatherOn(seq_len: c_int) bool {
    const st = qwen4Standin();
    if (st.attn_qsa or st.attn_sdpa) return false;
    if (!qsaBatchedGatherEnabled()) return false;
    if (!qsaGatherEnabled()) return false;
    if (seq_len <= 1) return qsaDecodeGatherEnabled();
    // Verify widths: the fused kernel or its union-gather fallback (`qsaBatchedGatherFloor`
    // says which one, and where).
    return qsaVerifyGatherEnabled() or qsaAttnKernelEnabled();
}

pub fn qsaBatchedGatherFloor(seq_len: c_int, quantized: bool) c_int {
    // The fused verify kernel reads O(budget) rows per row at every kv the indexer is active.
    if (qsaFusedVerifyServes(quantized, seq_len)) return 0;
    const verify_w = seq_len >= 2 and seq_len < FUSED256_MIN_Q_LEN;
    // Neither verify arm serves this KV type: the dense mask at every kv.
    if (verify_w and !qsaVerifyGatherEnabled()) return std.math.maxInt(c_int);
    if (seq_len >= 2) return @max(qsaGatherMinKv(), qsaVerifyGatherMinKvFor(quantized));
    return qsaGatherMinKv();
}


/// The newest SSM checkpoint takes a view of the slot's live
/// history at commit (`handoffQsaHistoryToLatest`): one copy per (slot ∪ entry).
pub fn qsaHistoryShareEnabled() bool {
    return transformer.qsa_history_share_override orelse true;
}

/// Virtual key index -> cache position for one query's block selection:
/// the `sel_len` tokens of its sorted blocks, then its own incomplete tail.
pub const ATTN_QSA256_KERNEL_HEADER = ATTN256_KERNEL_HEADER ++ kernelSource("plugins/qwen4_exp/kernels/attn_qsa256_header.metal");

/// msv_attn_qsa256: one threadgroup per (query token, kv head, batch). The
/// direct-index approach (gather each query's selected blocks, never a dense
/// [S, kv] mask) follows oMLX's Qwen4 exact QSA prefill (jundot/omlx PR
/// #3244, Apache-2.0); no code was ported — the kernel body is derived from
/// our own msv_attn_p256 (whose K/V staging their kernel credits in turn).
/// token's `gqa` query heads are the tile rows (NSG simdgroups x 8); its keys
/// are gathered by the token's sorted selected blocks (`blocks[b, s, :]`,
/// RATIO tokens each, INT_MAX past the row's count) followed by its own
/// incomplete tail — O(budget) per token, never O(kv). Fragment math,
/// staging and online softmax mirror msv_attn_p256.
pub const ATTN_QSA256_KERNEL_SOURCE = kernelSource("plugins/qwen4_exp/kernels/attn_qsa256.metal");
pub const ATTN_QSA256_2SEG_HEADER = "#define QSA_TWO_SEG 1\n" ++ ATTN_QSA256_KERNEL_HEADER;
pub const ATTN_QSA256_SYM8_HEADER = ATTN256_KERNEL_HEADER ++ kernelSource("plugins/qwen4_exp/kernels/attn_qsa256_sym8_header.metal");
pub const ATTN_QSA256_SYM8_SOURCE = kernelSource("plugins/qwen4_exp/kernels/attn_qsa256_sym8.metal");
pub const QSA_NAX_SYM8_HEADER = kernelSource("plugins/qwen4_exp/kernels/qsa_nax_sym8_header.metal");
pub const QSA_NAX_SYM8_SOURCE = kernelSource("plugins/qwen4_exp/kernels/qsa_nax_sym8.metal");

var attn_qsa256_kernel_cached: ?mlx.mlx_fast_metal_kernel = null;
var attn_qsa256_2seg_kernel_cached: ?mlx.mlx_fast_metal_kernel = null;

fn getAttnQsa256Kernel(two_seg: bool) !mlx.mlx_fast_metal_kernel {
    const cached = if (two_seg) &attn_qsa256_2seg_kernel_cached else &attn_qsa256_kernel_cached;
    if (cached.*) |kk| return kk;
    const input_names: []const [*:0]const u8 = if (two_seg) &.{ "q", "pk", "pv", "k", "v", "scl", "blocks" } else &.{ "q", "k", "v", "scl", "blocks" };
    const output_names = [_][*:0]const u8{"out"};
    const in_vec = mlx.mlx_vector_string_new_data(input_names.ptr, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new(
        if (two_seg) "msv_attn_qsa256_2seg" else "msv_attn_qsa256",
        in_vec,
        out_vec,
        ATTN_QSA256_KERNEL_SOURCE,
        if (two_seg) ATTN_QSA256_2SEG_HEADER else ATTN_QSA256_KERNEL_HEADER,
        false, // K/V are cache views
        false,
    );
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    cached.* = kernel;
    return kernel;
}

// The Metal JIT of a cooperative-tensor kernel happens at first eval, not at
// construction, so `qsaNaxArm` runs it once (tiny apply + eval, inference
// thread) and a failure latches the stock gather for the process.
var qsa_nax_os_cached: ?bool = null;
var qsa_nax_kernel_cached: [2][2]?mlx.mlx_fast_metal_kernel = @splat(@splat(null));
var qsa_nax_range_combine_kernel_cached: ?mlx.mlx_fast_metal_kernel = null;
const QsaNaxRangeCell = struct { failed: std.atomic.Value(u8) = .init(0) };
pub const qsa_nax_range_shared = @import("../../../sdk/util/shared.zig").Shared(QsaNaxRangeCell, "qsa_nax_range_failed", .{}, @This());

pub fn qsaNaxRangeFailed() bool {
    return qsa_nax_range_shared.get().failed.load(.acquire) != 0;
}

fn qsaNaxRangeMarkFailed(reason: []const u8) void {
    if (qsa_nax_range_shared.get().failed.swap(1, .acq_rel) == 0) {
        log.info("[qsa-gather] range-split disabled ({s}); staying on single-pass msv_qsa_nax\n", .{reason});
    }
}

var qsa_nax_range_logged: [2]bool = @splat(false);

/// Transient bytes held by the range-split partial accumulators (`[1, nsplit, Hq, S, 256]` f32
/// plus `[1, nsplit, Hq, S]` max/sum f32) when range slicing engages for one live layer.
/// Reads probe state without arming so pre-load context sizing never dispatches a kernel.
pub fn qsaNaxRangeTransientBytes(q_len: u64, kv_len: u64, n_heads: u64, gqa: c_int) u64 {
    if (!qsaNaxEnabled() or !qsaNaxOsOk() or !verifyQmmNaxAvailable() or qsaNaxProbeFailed() or qsaNaxRangeFailed()) return 0;
    const ql: c_int = @intCast(@min(q_len, std.math.maxInt(c_int)));
    const kvl: c_int = @intCast(@min(kv_len, std.math.maxInt(c_int)));
    const nsplit = qsaNaxRangeSplitCount(ql, kvl, qsaNaxPaired(gqa));
    if (nsplit <= 1) return 0;
    return @as(u64, @intCast(nsplit)) * n_heads * q_len * (256 + 2) * 4;
}
pub var qsa_nax_override: ?bool = null;
pub var qsa_nax_range_override: ?bool = null;

pub fn qsaNaxEnabled() bool {
    if (qsaNaxProbeFailed()) return false;
    return qsa_nax_override orelse true;
}

pub fn qsaNaxSymI8Enabled() bool {
    if (qsaNaxSymI8ProbeFailed()) return false;
    return qsa_nax_override orelse true;
}

fn qsaNaxOsSupported(version: []const u8) bool {
    return macosVersionAtLeast(version, 26, 3);
}

fn qsaNaxOsOk() bool {
    if (qsa_nax_os_cached) |v| return v;
    var version_buf: [64]u8 = undefined;
    const supported = qsaNaxOsSupported(macosProductVersion(&version_buf) orelse "");
    qsa_nax_os_cached = supported;
    return supported;
}

pub fn qsaNaxEligibleFrom(
    nax_available: bool,
    os_ver: []const u8,
    q_dtype: mlx.mlx_dtype,
    k_dtype: mlx.mlx_dtype,
    v_dtype: mlx.mlx_dtype,
    hd: c_int,
    gqa: c_int,
    q_len: c_int,
) bool {
    if (!nax_available) return false;
    if (!qsaNaxOsSupported(os_ver)) return false;
    if (q_dtype != .bfloat16 or k_dtype != .bfloat16 or v_dtype != .bfloat16) return false;
    if (hd != 256) return false;
    // The grouped heads are the rows of one 16-row tensor-unit tile.
    if (gqa < 8 or gqa > 16) return false;
    if (q_len < 16) return false;
    return true;
}

pub fn qsaNaxEligible(
    q_dtype: mlx.mlx_dtype,
    k_dtype: mlx.mlx_dtype,
    v_dtype: mlx.mlx_dtype,
    hd: c_int,
    gqa: c_int,
    q_len: c_int,
) bool {
    if (qsaNaxProbeFailed()) return false;
    return qsaNaxEligibleFrom(
        verifyQmmNaxAvailable(),
        if (qsaNaxOsOk()) "26.3" else "26.2",
        q_dtype,
        k_dtype,
        v_dtype,
        hd,
        gqa,
        q_len,
    );
}

/// Process-wide under `-Dunits` (sdk/util/shared.zig): armed by `trunk_load` in
/// `engine-modules`, read by both the trunk unit and the MTP head's unit so a probe
/// failure latch in one unit is visible in the other.
/// Bits 0..1 hold the dense/BF16 NAX verdict (0=untried, 1=failed, 2=passed);
/// bits 2..3 hold the independent `sym_i8` gs=16 NAX verdict.
pub const qsa_nax_probe_shared = shared.Shared(std.atomic.Value(u8), "qsa_nax_probe", .init(0), @This());
pub var qsa_nax_probe_fail_override: bool = false;
pub var qsa_nax_probe_flip_override: bool = false;
pub var qsa_nax_probe_flip_sym_i8_override: bool = false;
var qsa_nax_kernel_builds: usize = 0;
pub var qsa_gather_used_nax: bool = false;
pub var qsa_gather_used_pair: bool = false;

fn probeLoadBits(shift: u3) u8 {
    return (qsa_nax_probe_shared.get().load(.acquire) >> shift) & 0x03;
}

fn probeStoreBits(shift: u3, val: u8) void {
    const mask: u8 = @as(u8, 0x03) << shift;
    const shifted: u8 = (val & 0x03) << shift;
    const cell = qsa_nax_probe_shared.get();
    var cur = cell.load(.acquire);
    while (true) {
        const next = (cur & ~mask) | shifted;
        if (cell.cmpxchgWeak(cur, next, .acq_rel, .acquire)) |actual| {
            cur = actual;
        } else {
            return;
        }
    }
}

/// Simdgroups a gather threadgroup runs: the stock kernel one per 8 grouped heads, or two when a threadgroup holds
/// two queries (NAX always runs the two 128-dim halves).
pub fn qsaGatherNsg(nax: bool, paired: bool, gqa: c_int) c_int {
    return if (nax or paired) 2 else @divTrunc(gqa + 7, 8);
}

pub var qsa_pair_override: ?bool = null;

/// The stock kernel holds two adjacent queries a threadgroup when 8 grouped heads fill one simdgroup each (Qwen4):
/// the pair walks the union of its block lists, so overlapping picks are staged once for both.
pub fn qsaStockPaired(gqa: c_int, topk: c_int, ratio: c_int) bool {
    return gqa == 8 and topk == QSA_NAX_TOPK and ratio == QSA_NAX_RATIO and (qsa_pair_override orelse env.notOff(.QWEN4_QSA_PAIR));
}

/// The stock kernel's K/V tile: BK keys of 256 bf16, 8 pad.
pub fn qsaGatherTileBytes(bk: c_int) usize {
    return @as(usize, @intCast(bk)) * (256 + 8) * 2;
}

/// A paired stock threadgroup's bytes: the K/V tile, the union list, its prefix counts and two totals.
pub const qsa_pair_tg_bytes: usize = qsaGatherTileBytes(QSA_GATHER_BK_DEFAULT) + (2 * 512 + 2) * 4 + (512 + 2) * 2 + 2 * 4;

/// A NAX tile holds two queries when 8 grouped heads fill half its 16 rows (Qwen4: 16 heads over 2).
pub fn qsaNaxPaired(gqa: c_int) bool {
    return gqa == 8;
}

/// A paired tile's threadgroup bytes: the score exchange, the union list, its prefix counts and two totals.
pub const qsa_nax_pair_tg_bytes: usize = 2 * 8 * 32 * 4 + (2 * 512 + 2) * 4 + (512 + 2) * 2 + 2 * 4;

/// Gather threadgroups along the queries: a paired tile takes two (an odd count's last query alone).
pub fn qsaGatherGroups(q_len: c_int, paired: bool) c_int {
    return if (paired) @divTrunc(q_len + 1, 2) else q_len;
}
pub var qsa_gather_engaged_stock: u32 = 0;
pub var qsa_gather_engaged_nax: u32 = 0;

pub fn qsaNaxProbeFailed() bool {
    return probeLoadBits(0) == 1;
}

pub fn qsaNaxSymI8ProbeFailed() bool {
    return probeLoadBits(2) == 1;
}

pub fn qsaNaxArm() void {
    if (qsa_nax_probe_fail_override) {
        probeStoreBits(0, 1);
        probeStoreBits(2, 1);
        return;
    }
    const need_dense = probeLoadBits(0) == 0;
    const need_sym = probeLoadBits(2) == 0;
    if (!need_dense and !need_sym) return;
    if (qsa_nax_override) |v| if (!v) return;
    if (!verifyQmmNaxAvailable()) return;
    if (!qsaNaxOsOk()) return;
    if (need_dense) {
        const ok = qsaNaxRunProbe();
        probeStoreBits(0, if (ok) 2 else 1);
    }
    if (need_sym) {
        const ok = qsaNaxRunSymI8Probe();
        probeStoreBits(2, if (ok) 2 else 1);
    }
}

const QSA_NAX_PROBE_FLOOR: f32 = 4.9e-4;
const QSA_NAX_SYM_I8_PROBE_FLOOR: f32 = 2.0e-3;

fn qsaGatherSymI8ProbeDispatch(
    s: mlx.mlx_stream,
    q: mlx.mlx_array,
    kq: mlx.mlx_array,
    vq: mlx.mlx_array,
    ksc: mlx.mlx_array,
    vsc: mlx.mlx_array,
    scale: f32,
    blocks: mlx.mlx_array,
    ratio: c_int,
    nax: bool,
) ?mlx.mlx_array {
    const kernel = getQsaGatherSym8Kernel(nax) catch return null;
    const qs = mlx.getShape(q);
    const ks = mlx.getShape(kq);
    const gqa: c_int = @divTrunc(qs[1], ks[1]);
    const nsg: c_int = if (nax) 8 else if (gqa > 16) 4 else if (gqa > 8) 2 else 1;
    const one = [_]c_int{1};
    const scl_data = [_]f32{scale};
    const scl = mlx.mlx_array_new_data(&scl_data, &one, 1, .float32);
    defer _ = mlx.mlx_array_free(scl);
    const config = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(config);
    const o_shape = [_]c_int{ qs[0], qs[1], qs[2], 256 };
    if (mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &o_shape, 4, .bfloat16) != 0) return null;
    if (nax) {
        if (mlx.mlx_fast_metal_kernel_config_set_grid(config, qs[2] * 256, ks[1], qs[0]) != 0) return null;
        if (mlx.mlx_fast_metal_kernel_config_set_thread_group(config, 256, 1, 1) != 0) return null;
    } else {
        if (mlx.mlx_fast_metal_kernel_config_set_grid(config, qs[2] * 32, ks[1] * nsg, qs[0]) != 0) return null;
        if (mlx.mlx_fast_metal_kernel_config_set_thread_group(config, 32, nsg, 1) != 0) return null;
        if (mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "NSG", nsg) != 0) return null;
        if (mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "BK", QSA_GATHER_BK_DEFAULT) != 0) return null;
    }
    if (mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "T", .bfloat16) != 0) return null;
    if (mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "RATIO", ratio) != 0) return null;
    if (mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "GS", 16) != 0) return null;
    const inputs_arr = [_]mlx.mlx_array{ q, kq, vq, scl, blocks, ksc, vsc };
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs_arr, inputs_arr.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    var outputs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs_vec);
    if (mlx.mlx_fast_metal_kernel_apply(&outputs_vec, kernel, inputs_vec, config, s) != 0) return null;
    if (mlx.mlx_vector_array_size(outputs_vec) != 1) return null;
    var out = mlx.mlx_array_new();
    if (mlx.mlx_vector_array_get(&out, outputs_vec, 0) != 0) {
        _ = mlx.mlx_array_free(out);
        return null;
    }
    if (mlx.mlx_array_eval(out) != 0) {
        _ = mlx.mlx_array_free(out);
        return null;
    }
    return out;
}

fn qsaNaxRunSymI8Probe() bool {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return false;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return false;
    return qsaNaxProbeSymI8Heads(s, 24) and qsaNaxProbeSymI8Heads(s, 16);
}

fn qsaNaxProbeSymI8Heads(s: mlx.mlx_stream, hq: c_int) bool {
    const q = qsaProbeLcgBf16(s, &[_]c_int{ 1, hq, 16, 256 }, 0x9A7E016) orelse return false;
    defer _ = mlx.mlx_array_free(q);
    const k = qsaProbeLcgBf16(s, &[_]c_int{ 1, 2, 16, 256 }, 0x51A2002) orelse return false;
    defer _ = mlx.mlx_array_free(k);
    const v = qsaProbeLcgBf16(s, &[_]c_int{ 1, 2, 16, 256 }, 0xC0FFEE3) orelse return false;
    defer _ = mlx.mlx_array_free(v);
    var blk: [16 * 512]i32 = undefined;
    for (0..16) |r| {
        const complete = (r + 1) / 4;
        for (0..512) |b| blk[r * 512 + b] = if (b < complete) @intCast(b) else std.math.maxInt(i32);
    }
    const bshape = [_]c_int{ 1, 16, 512 };
    const blocks = mlx.mlx_array_new_data(&blk, &bshape, 3, .int32);
    defer _ = mlx.mlx_array_free(blocks);
    const scale: f32 = 1.0 / 16.0;
    const ratio: c_int = 4;
    var qk = kv_quant.quantizeSymI8(s, k, 16) catch return false;
    defer qk.deinit();
    var qv = kv_quant.quantizeSymI8(s, v, 16) catch return false;
    defer qv.deinit();
    const kd = kv_quant.dequantizeSymI8(s, qk.q, qk.scales, 16, .bfloat16) catch return false;
    defer _ = mlx.mlx_array_free(kd);
    const vd = kv_quant.dequantizeSymI8(s, qv.q, qv.scales, 16, .bfloat16) catch return false;
    defer _ = mlx.mlx_array_free(vd);
    const stock = qsaGatherSymI8ProbeDispatch(s, q, qk.q, qv.q, qk.scales, qv.scales, scale, blocks, ratio, false) orelse return false;
    defer _ = mlx.mlx_array_free(stock);
    var nax = qsaGatherSymI8ProbeDispatch(s, q, qk.q, qv.q, qk.scales, qv.scales, scale, blocks, ratio, true) orelse return false;
    defer _ = mlx.mlx_array_free(nax);
    if (qsa_nax_probe_flip_sym_i8_override) {
        const flipped = qsaProbeCorruptFirst(s, nax) orelse return false;
        _ = mlx.mlx_array_free(nax);
        nax = flipped;
    }
    const ref = qsaGatherF32Reference(q, kd, vd, scale, blocks, ratio, s) catch return false;
    defer _ = mlx.mlx_array_free(ref);
    if (!qsaProbeAllFinite(s, nax) or !qsaProbeAllFinite(s, stock) or !qsaProbeAllFinite(s, ref)) {
        log.info("[qsa-gather] disabled: sym_i8 gs=16 probe mismatch (non-finite)\n", .{});
        return false;
    }
    const max_stock = qsaProbeMaxAbsDiff(s, stock, ref) orelse return false;
    const max_nax = qsaProbeMaxAbsDiff(s, nax, ref) orelse return false;
    // `msv_qsa_nax_sym8` unpacks K/V to fp16 while stock computes in fp32 (up to ~2 BF16 ULPs).
    if (!(max_nax <= @max(2.0 * max_stock, QSA_NAX_SYM_I8_PROBE_FLOOR))) {
        log.info("[qsa-gather] disabled: sym_i8 gs=16 probe mismatch (nax vs stock)\n", .{});
        return false;
    }
    return true;
}

fn qsaGatherProbeDispatch(
    s: mlx.mlx_stream,
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    scale: f32,
    blocks: mlx.mlx_array,
    ratio: c_int,
    nax: bool,
) ?mlx.mlx_array {
    const kernel = (if (nax) getQsaNaxKernel(false, false) else getAttnQsa256Kernel(false)) catch return null;
    const qs = mlx.getShape(q);
    const ks = mlx.getShape(k);
    const gqa: c_int = @divTrunc(qs[1], ks[1]);
    const paired = nax and qsaNaxPaired(gqa);
    const nsg = qsaGatherNsg(nax, paired, gqa);
    const bk: c_int = if (nax) 32 else qsaGatherBk();
    const one = [_]c_int{1};
    const scl_data = [_]f32{scale};
    const scl = mlx.mlx_array_new_data(&scl_data, &one, 1, .float32);
    defer _ = mlx.mlx_array_free(scl);
    const config = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(config);
    const o_shape = [_]c_int{ qs[0], qs[1], qs[2], 256 };
    if (mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &o_shape, 4, .bfloat16) != 0) return null;
    if (mlx.mlx_fast_metal_kernel_config_set_grid(config, qsaGatherGroups(qs[2], paired) * 32, ks[1] * nsg, qs[0]) != 0) return null;
    if (mlx.mlx_fast_metal_kernel_config_set_thread_group(config, 32, nsg, 1) != 0) return null;
    if (mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "T", .bfloat16) != 0) return null;
    if (mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "NSG", nsg) != 0) return null;
    if (mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "BK", bk) != 0) return null;
    if (mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "RATIO", ratio) != 0) return null;
    if (nax and mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "GQA", gqa) != 0) return null;
    if (mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "PAIR", @intFromBool(paired)) != 0) return null;
    const inputs_arr = [_]mlx.mlx_array{ q, k, v, scl, blocks };
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs_arr, inputs_arr.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    var outputs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs_vec);
    if (mlx.mlx_fast_metal_kernel_apply(&outputs_vec, kernel, inputs_vec, config, s) != 0) return null;
    if (mlx.mlx_vector_array_size(outputs_vec) != 1) return null;
    var out = mlx.mlx_array_new();
    if (mlx.mlx_vector_array_get(&out, outputs_vec, 0) != 0) {
        _ = mlx.mlx_array_free(out);
        return null;
    }
    if (mlx.mlx_array_eval(out) != 0) {
        _ = mlx.mlx_array_free(out);
        return null;
    }
    return out;
}

/// Both grouped-head geometries the kernel serves (Flash Next's 24 query heads, Qwen4's 16) against the stock kernel.
fn qsaNaxRunProbe() bool {
    if (mlx.noGpuBackend()) return false;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return false;
    return qsaNaxProbeHeads(s, 24) and qsaNaxProbeHeads(s, 16);
}

fn qsaNaxProbeHeads(s: mlx.mlx_stream, hq: c_int) bool {
    const q = qsaProbeLcgBf16(s, &[_]c_int{ 1, hq, 16, 256 }, 0x9A7E016) orelse return false;
    defer _ = mlx.mlx_array_free(q);
    const k = qsaProbeLcgBf16(s, &[_]c_int{ 1, 2, 16, 256 }, 0x51A2002) orelse return false;
    defer _ = mlx.mlx_array_free(k);
    const v = qsaProbeLcgBf16(s, &[_]c_int{ 1, 2, 16, 256 }, 0xC0FFEE3) orelse return false;
    defer _ = mlx.mlx_array_free(v);
    var blk: [16 * 512]i32 = undefined;
    for (0..16) |r| {
        const complete = (r + 1) / 4;
        for (0..512) |b| blk[r * 512 + b] = if (b < complete) @intCast(b) else std.math.maxInt(i32);
    }
    const bshape = [_]c_int{ 1, 16, 512 };
    const blocks = mlx.mlx_array_new_data(&blk, &bshape, 3, .int32);
    defer _ = mlx.mlx_array_free(blocks);
    const scale: f32 = 1.0 / 16.0;
    const ratio: c_int = 4;
    const stock = qsaGatherProbeDispatch(s, q, k, v, scale, blocks, ratio, false) orelse return false;
    defer _ = mlx.mlx_array_free(stock);
    var nax = qsaGatherProbeDispatch(s, q, k, v, scale, blocks, ratio, true) orelse return false;
    defer _ = mlx.mlx_array_free(nax);
    if (qsa_nax_probe_flip_override) {
        const flipped = qsaProbeCorruptFirst(s, nax) orelse return false;
        _ = mlx.mlx_array_free(nax);
        nax = flipped;
    }
    const ref = qsaGatherF32Reference(q, k, v, scale, blocks, ratio, s) catch return false;
    defer _ = mlx.mlx_array_free(ref);
    if (!qsaProbeAllFinite(s, nax) or !qsaProbeAllFinite(s, stock) or !qsaProbeAllFinite(s, ref)) {
        log.info("[qsa-gather] disabled: probe mismatch (non-finite)\n", .{});
        return false;
    }
    const max_stock = qsaProbeMaxAbsDiff(s, stock, ref) orelse return false;
    const max_nax = qsaProbeMaxAbsDiff(s, nax, ref) orelse return false;
    if (!(max_nax <= @max(1.5 * max_stock, QSA_NAX_PROBE_FLOOR))) {
        log.info("[qsa-gather] disabled: probe mismatch (nax vs stock)\n", .{});
        return false;
    }
    // Also probe the range-split variant on the paired geometry (gqa == 8, hq == 16): a mismatch
    // disables range-split while keeping single-pass NAX armed.
    const gqa: c_int = @divTrunc(hq, 2);
    if (qsaNaxPaired(gqa)) {
        const one_p = [_]c_int{1};
        const scl_p = mlx.mlx_array_new_data(&[_]f32{scale}, &one_p, 1, .float32);
        defer _ = mlx.mlx_array_free(scl_p);
        if (qsaNaxRangeSplit(s, &.{ q, k, v, scl_p, blocks }, &[_]c_int{ 1, hq, 16, 256 }, 2, gqa, 4)) |r_out| {
            defer _ = mlx.mlx_array_free(r_out);
            if (mlx.mlx_array_eval(r_out) != 0 or !qsaProbeAllFinite(s, r_out)) {
                qsaNaxRangeMarkFailed("non-finite");
            } else if (qsaProbeMaxAbsDiff(s, r_out, ref)) |max_r| {
                if (!(max_r <= @max(1.5 * max_stock, QSA_NAX_PROBE_FLOOR))) qsaNaxRangeMarkFailed("probe mismatch");
            } else {
                qsaNaxRangeMarkFailed("diff unavailable");
            }
        } else |_| {
            qsaNaxRangeMarkFailed("dispatch error");
        }
    }
    return true;
}

/// Kernel geometry constants for `qsa_nax.metal` / `qsa_nax_header.metal`.
pub const QSA_NAX_RATIO: c_int = 4; // 4 tokens per block (fm & 3 / shift >> 2)
pub const QSA_NAX_TOPK: c_int = 512; // `constant int TOPK = 512` in qsa_nax_header.metal
pub const QSA_NAX_GQA_MIN: c_int = 8; // one 16-row tensor-unit tile holds 8..16 grouped heads
pub const QSA_NAX_GQA_MAX: c_int = 16;
pub const QSA_NAX_TILE_KEYS: usize = 32; // SB=8 blocks x 4 tokens/block per loop step

/// Whether the M5+ NAX QSA kernel is armed and ready for split-K verify (`S = 2..15`).
pub fn qsaNaxReady() bool {
    qsaNaxArm();
    return qsaNaxEnabled() and qsaNaxOsOk() and verifyQmmNaxAvailable() and !qsaNaxProbeFailed();
}

/// Whether the M5+ NAX sym_i8 gs=16 QSA prefill kernel is armed and ready.
pub fn qsaNaxSymI8Ready() bool {
    qsaNaxArm();
    return qsaNaxSymI8Enabled() and qsaNaxOsOk() and verifyQmmNaxAvailable() and !qsaNaxSymI8ProbeFailed();
}

/// Past the split-K widths: gather a packed sym_i8 cache in place when the cache exceeds the dense
/// rebuild cap (`QSA_DENSE_REBUILD_MAX_KV`) or when each packed row is staged at most
/// `QSA_PACKED_GATHER_MAX_REUSE` times.
pub const QSA_PACKED_GATHER_MAX_REUSE: u64 = 4;
pub const QSA_DENSE_REBUILD_MAX_KV: c_int = 65_536;

pub fn qsaPackedGatherServes(seq_len: c_int, kv: c_int, kb: c_int, ratio: c_int) bool {
    if (seq_len <= 0 or kv <= 0 or kb <= 0 or ratio <= 0) return false;
    if (kv > QSA_DENSE_REBUILD_MAX_KV) return true;
    const staged: u64 = @as(u64, @intCast(seq_len)) * @as(u64, @intCast(kb)) * @as(u64, @intCast(ratio));
    return staged <= QSA_PACKED_GATHER_MAX_REUSE * @as(u64, @intCast(kv));
}

/// On M5+ NAX, `msv_qsa_nax_sym8` beats unpaired BF16 gather at `gqa in 9..16` across all sparse
/// prefill chunks; at `gqa <= 8`, `kv <= 64k` stays on paired BF16 NAX (`kv > 64k` takes sym8 directly).
pub fn qsaPackedGatherServesView(view: *const DenseKVView, gqa: c_int, seq_len: c_int, kv: c_int, kb: c_int, ratio: c_int) bool {
    if (!view.isSym8() or view.bits != 8 or view.group_size != 16) return false;
    if (seq_len <= 0 or kv < seq_len or kb <= 0 or ratio <= 0) return false;
    if (qsaPackedGatherServes(seq_len, kv, kb, ratio)) return true;
    return gqa > 8 and gqa <= 16 and verifyQmmNaxAvailable() and qsaNaxOsOk() and qsaNaxSymI8Enabled();
}

/// [stock, nax] sym8gs16 QSA prefill gather kernels.
var qsa_gather_sym8_kernels: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };

fn getQsaGatherSym8Kernel(nax: bool) !mlx.mlx_fast_metal_kernel {
    if (nax and !verifyQmmNaxAvailable()) return error.NaxUnavailable;
    const slot = &qsa_gather_sym8_kernels[@intFromBool(nax)];
    if (slot.*) |kernel| return kernel;
    const names = [_][*:0]const u8{ "q", "k", "v", "scl", "blocks", "ksc", "vsc" };
    const outputs = [_][*:0]const u8{"out"};
    const in_vec = mlx.mlx_vector_string_new_data(&names, names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&outputs, outputs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const name: [*:0]const u8 = if (nax) "msv_qsa_nax_sym8" else "msv_attn_qsa256_sym8";
    const source: [*:0]const u8 = if (nax) QSA_NAX_SYM8_SOURCE else ATTN_QSA256_SYM8_SOURCE;
    const header: [*:0]const u8 = if (nax) QSA_NAX_SYM8_HEADER else ATTN_QSA256_SYM8_HEADER;
    const kernel = mlx.mlx_fast_metal_kernel_new(name, in_vec, out_vec, source, header, false, false);
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    slot.* = kernel;
    return kernel;
}

fn qsaBaseAligned(a: mlx.mlx_array, align_bytes: usize) bool {
    var avail = false;
    if (mlx._mlx_array_is_available(&avail, a) != 0 or !avail) return true;
    const addr: usize = switch (mlx.mlx_array_dtype(a)) {
        .uint32 => @intFromPtr(mlx.mlx_array_data_uint32(a) orelse return true),
        .float16 => @intFromPtr(mlx.mlx_array_data_float16(a) orelse return true),
        .bfloat16 => @intFromPtr(mlx.mlx_array_data_bfloat16(a) orelse return true),
        .float32 => @intFromPtr(mlx.mlx_array_data_float32(a) orelse return true),
        else => @intFromPtr(mlx.mlx_array_data_uint8(a) orelse return true),
    };
    return addr % align_bytes == 0;
}

const QsaSym8CfgKey = struct {
    q_shape: ShapeKey,
    h_kv: c_int,
    nsg: c_int,
    bk: c_int,
    ratio: c_int,
    nax: bool,
    k_blocks: c_int,
};
var qsa_sym8_cfgs = QsaCfgCache(QsaSym8CfgKey, 1){};
var qsa_sym8_engaged_bits: OneShotBits = .{};

/// Block-gathered QSA prefill attention straight off a `sym_i8` gs=16 cache (`D=256`).
/// Uses Metal 4 MPP NAX (`msv_qsa_nax_sym8`) on M5+ when armed and aligned, falling back
/// cleanly to non-NAX `msv_attn_qsa256_sym8` on M1-M4 or probe failure.
pub fn gatherQsa256SymI8(
    s: mlx.mlx_stream,
    q: mlx.mlx_array,
    view: *const DenseKVView,
    scale: f32,
    blocks: mlx.mlx_array,
    ratio: c_int,
) !?mlx.mlx_array {
    if (!qsaGatherEnabled() or !qsaAttnKernelEnabled() or !mlx.streamIsGpu(s)) return null;
    if (!view.isSym8() or view.bits != 8 or view.group_size != 16) return null;
    const k = view.k_triple_q;
    const v = view.v_triple_q;
    const ksc = view.k_triple_scales;
    const vsc = view.v_triple_scales;
    if (blocks.ctx == null or mlx.mlx_array_ndim(blocks) != 3 or mlx.mlx_array_dtype(blocks) != .int32) return null;
    if (mlx.mlx_array_ndim(q) != 4 or mlx.mlx_array_ndim(k) != 4 or mlx.mlx_array_ndim(v) != 4) return null;
    if (mlx.mlx_array_ndim(ksc) != 4 or mlx.mlx_array_ndim(vsc) != 4) return null;
    if (mlx.mlx_array_dtype(q) != .bfloat16 or mlx.mlx_array_dtype(k) != .uint32 or mlx.mlx_array_dtype(v) != .uint32) return null;
    if (mlx.mlx_array_dtype(ksc) != .float16 or mlx.mlx_array_dtype(vsc) != .float16) return null;
    const qs = mlx.getShape(q);
    const ks = mlx.getShape(k);
    const vs = mlx.getShape(v);
    const bs = mlx.getShape(blocks);
    const kscs = mlx.getShape(ksc);
    const vscs = mlx.getShape(vsc);
    if (qs[3] != 256 or ks[3] != 64 or vs[3] != 64 or kscs[3] != 16 or vscs[3] != 16) return null;
    if (ks[1] <= 0 or @rem(qs[1], ks[1]) != 0) return null;
    const gqa: c_int = @divTrunc(qs[1], ks[1]);
    if (gqa <= 0 or gqa > 64) return null;
    if (ks[2] < qs[2] or ks[2] != vs[2] or ks[1] != vs[1] or ks[0] != qs[0] or vs[0] != qs[0]) return null;
    if (kscs[0] != ks[0] or kscs[1] != ks[1] or kscs[2] != ks[2]) return null;
    if (vscs[0] != ks[0] or vscs[1] != ks[1] or vscs[2] != ks[2]) return null;
    if (bs[0] != qs[0] or bs[1] != qs[2] or bs[2] <= 0 or ratio <= 0) return null;

    // Ensure q and blocks are row-contiguous; check K/V/scale views when evaluated.
    var q_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_c);
    try mlx.check(mlx.mlx_contiguous(&q_c, q, false, s));
    var b_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b_c);
    try mlx.check(mlx.mlx_contiguous(&b_c, blocks, false, s));

    var nax_kv_aligned = qsaBaseAligned(q_c, 8) and qsaBaseAligned(k, 8) and qsaBaseAligned(v, 8) and
        qsaBaseAligned(ksc, 4) and qsaBaseAligned(vsc, 4);
    if (mlx.arrayStridesIfAvailable(q_c)) |qst| {
        if (qst[3] != 1 or !qsaBaseAligned(q_c, 4) or qst[1] % 2 != 0 or qst[2] % 2 != 0 or (qs[0] > 1 and qst[0] % 2 != 0)) return null;
        if (qst[1] % 4 != 0 or qst[2] % 4 != 0 or (qs[0] > 1 and qst[0] % 4 != 0)) nax_kv_aligned = false;
    }
    if (mlx.arrayStridesIfAvailable(k)) |kst| {
        if (kst[3] != 1) return null;
        for ([_]usize{ 0, 1, 2 }) |axis| if (ks[axis] > 1 and kst[axis] % 2 != 0) {
            nax_kv_aligned = false;
        };
    }
    if (mlx.arrayStridesIfAvailable(v)) |vst| {
        if (vst[3] != 1) return null;
        for ([_]usize{ 0, 1, 2 }) |axis| if (vs[axis] > 1 and vst[axis] % 2 != 0) {
            nax_kv_aligned = false;
        };
    }
    if (mlx.arrayStridesIfAvailable(ksc)) |ksc_st| {
        if (ksc_st[3] != 1) return null;
        if (ksc_st[1] % 2 != 0 or ksc_st[2] % 2 != 0) nax_kv_aligned = false;
    }
    if (mlx.arrayStridesIfAvailable(vsc)) |vsc_st| {
        if (vsc_st[3] != 1) return null;
        if (vsc_st[1] % 2 != 0 or vsc_st[2] % 2 != 0 or (qs[0] > 1 and vsc_st[0] % 2 != 0)) nax_kv_aligned = false;
    }

    qsaNaxArm();
    var use_nax = qsaNaxSymI8Enabled() and verifyQmmNaxAvailable() and qsaNaxOsOk() and gqa >= 1 and gqa <= 16 and nax_kv_aligned;
    const kernel = if (use_nax)
        getQsaGatherSym8Kernel(true) catch blk: {
            probeStoreBits(2, 1);
            use_nax = false;
            break :blk getQsaGatherSym8Kernel(false) catch return null;
        }
    else
        getQsaGatherSym8Kernel(false) catch return null;

    qsa_gather_used_nax = use_nax;
    qsa_gather_used_pair = false;

    const one = [_]c_int{1};
    const scl_data = [_]f32{scale};
    const scl = mlx.mlx_array_new_data(&scl_data, &one, 1, .float32);
    defer _ = mlx.mlx_array_free(scl);

    const nsg: c_int = if (use_nax or gqa > 32) 8 else if (gqa > 16) 4 else if (gqa > 8) 2 else 1;
    const bk: c_int = QSA_GATHER_BK_DEFAULT;
    const key = QsaSym8CfgKey{
        .q_shape = ShapeKey.from(qs),
        .h_kv = ks[1],
        .nsg = nsg,
        .bk = bk,
        .ratio = ratio,
        .nax = use_nax,
        .k_blocks = bs[2],
    };
    const cfgs: [1]mlx.mlx_fast_metal_kernel_config = qsa_sym8_cfgs.get(key) orelse blk: {
        const config = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(config);
        const o_shape = [_]c_int{ qs[0], qs[1], qs[2], 256 };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &o_shape, 4, .bfloat16));
        if (use_nax) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, qs[2] * 256, ks[1], qs[0]));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, 256, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "T", .bfloat16));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "RATIO", ratio));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "GS", 16));
        } else {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, qs[2] * 32, ks[1] * nsg, qs[0]));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, 32, nsg, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "T", .bfloat16));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "NSG", nsg));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "BK", bk));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "RATIO", ratio));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "GS", 16));
        }
        qsa_sym8_cfgs.put(key, .{config});
        break :blk .{config};
    };

    const inputs = [_]mlx.mlx_array{ q_c, k, v, scl, b_c, ksc, vsc };
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    var outputs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, kernel, inputs_vec, cfgs[0], s));
    if (mlx.mlx_vector_array_size(outputs_vec) != 1) return error.MetalKernelBadOutputCount;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, outputs_vec, 0));
    if (qsa_sym8_engaged_bits.take(@intFromBool(use_nax))) {
        log.info("[qsa-gather] engaged: {s} S={d} kv={d} blocks={d} sym_i8/gs16\n", .{
            if (use_nax) "msv_qsa_nax_sym8" else "msv_attn_qsa256_sym8",
            qs[2],
            ks[2],
            bs[2],
        });
    }
    return out;
}

/// Alignment check for `qsa_nax.metal`'s 16-byte `vec<bfloat, 8>` loads on `q`, `k`, `v` and contiguous `blocks`.
/// Evaluated inputs are checked via their true strides; unevaluated `q`/`blocks` are made row-contiguous
/// by callers, and unevaluated `k`/`v` are cache views.
pub fn qsaNaxAligned(q: mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array, blocks: mlx.mlx_array) bool {
    if (!attn256Base16Aligned(q) or !attn256Base16Aligned(k) or !attn256Base16Aligned(v)) return false;
    inline for (.{ q, k, v }) |a| {
        if (mlx.arrayStridesIfAvailable(a)) |st| {
            if (st[3] != 1 or @rem(st[1], 8) != 0 or @rem(st[2], 8) != 0) return false;
        }
    }
    if (mlx.arrayStridesIfAvailable(blocks)) |bst| {
        if (bst[2] != 1) return false;
    }
    return true;
}

pub const QSA_NAX_SOURCE = kernelSource("plugins/qwen4_exp/kernels/qsa_nax.metal");
pub const QSA_NAX_HEADER = kernelSource("plugins/qwen4_exp/kernels/qsa_nax_header.metal");
pub const QSA_NAX_RANGE_HEADER = QSA_NAX_HEADER ++ "\n#define QSA_NAX_RANGE_SPLIT 1\n";
pub const QSA_NAX_RANGE_2SEG_HEADER = "#define QSA_TWO_SEG 1\n" ++ QSA_NAX_RANGE_HEADER;
pub const QSA_NAX_2SEG_HEADER = "#define QSA_TWO_SEG 1\n" ++ QSA_NAX_HEADER;
pub const QSA_NAX_RANGE_COMBINE_SOURCE = kernelSource("plugins/qwen4_exp/kernels/qsa_nax_range_combine.metal");

/// Minimum query rows and KV length where 1D KV-address-range SLC slicing engages on paired
/// NAX prefill (`R=4` keeps each slice inside M5's SLC while balancing skewed real-world picks).
pub const QSA_NAX_RANGE_MIN_Q: c_int = 512;
/// Minimum KV length before SLC range-slicing engages: below 32K (~32 MB per KV head) the
/// working set already fits in SLC and single-pass `msv_qsa_nax_precise` stays untouched
/// (avoiding both extra transient memory and softmax reordering on <=32K prompts).
pub const QSA_NAX_RANGE_MIN_KV: c_int = 32768;

pub fn qsaNaxRangeSplitCount(q_len: c_int, kv_len: c_int, paired: bool) c_int {
    if (qsa_nax_range_override) |v| if (!v) return 1;
    if (!paired or q_len < QSA_NAX_RANGE_MIN_Q or kv_len < QSA_NAX_RANGE_MIN_KV) return 1;
    return 4;
}

fn getQsaNaxRangeCombineKernel() !mlx.mlx_fast_metal_kernel {
    if (qsa_nax_range_combine_kernel_cached) |kernel| return kernel;
    const names = [_][*:0]const u8{ "pacc", "pml" };
    const outputs = [_][*:0]const u8{"out"};
    const in_vec = mlx.mlx_vector_string_new_data(&names, names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&outputs, outputs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new(
        "msv_qsa_nax_range_combine",
        in_vec,
        out_vec,
        QSA_NAX_RANGE_COMBINE_SOURCE,
        "",
        true,
        false,
    );
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    qsa_nax_range_combine_kernel_cached = kernel;
    return kernel;
}

pub fn qsaNaxRangeSplit(
    s: mlx.mlx_stream,
    inputs: []const mlx.mlx_array,
    qs: []const c_int,
    h_kv: c_int,
    gqa: c_int,
    nsplit: c_int,
) !mlx.mlx_array {
    std.debug.assert(inputs.len == 5 or inputs.len == 7);
    const r_kern = try getQsaNaxKernel(inputs.len == 7, true);
    const nq_grp = qsaGatherGroups(qs[2], true);
    const r_cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(r_cfg);
    const pacc_shape = [_]c_int{ qs[0], qs[1], qs[2], nsplit * 256 };
    const pml_shape = [_]c_int{ qs[0], qs[1], qs[2], nsplit * 2 };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(r_cfg, &pacc_shape, 4, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(r_cfg, &pml_shape, 4, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(r_cfg, h_kv * nsplit * nq_grp * 32, 2, qs[0]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(r_cfg, 32, 2, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(r_cfg, "GQA", gqa));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(r_cfg, "PAIR", 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(r_cfg, "TOPK", QSA_NAX_TOPK));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(r_cfg, "PT", .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(r_cfg, "PV_TERMS", 2));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(r_cfg, "NSPLIT", nsplit));

    const r_in_vec = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(r_in_vec);
    var r_outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(r_outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&r_outs, r_kern, r_in_vec, r_cfg, s));
    if (mlx.mlx_vector_array_size(r_outs) != 2) return error.MetalKernelBadOutputCount;
    var pacc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pacc);
    var pml = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pml);
    try mlx.check(mlx.mlx_vector_array_get(&pacc, r_outs, 0));
    try mlx.check(mlx.mlx_vector_array_get(&pml, r_outs, 1));

    const c_kern = try getQsaNaxRangeCombineKernel();
    const nrows = qs[0] * qs[1] * qs[2];
    const ntg = @divTrunc(nrows + 3, 4);
    const c_cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(c_cfg);
    const o_shape = [_]c_int{ qs[0], qs[1], qs[2], 256 };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_cfg, &o_shape, 4, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c_cfg, ntg * 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c_cfg, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_cfg, "NSPLIT", nsplit));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_cfg, "NROWS", nrows));

    const c_ins = [_]mlx.mlx_array{ pacc, pml };
    const c_in_vec = mlx.mlx_vector_array_new_data(&c_ins, c_ins.len);
    defer _ = mlx.mlx_vector_array_free(c_in_vec);
    var c_outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(c_outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&c_outs, c_kern, c_in_vec, c_cfg, s));
    if (mlx.mlx_vector_array_size(c_outs) != 1) return error.MetalKernelBadOutputCount;
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&out, c_outs, 0));
    return out;
}

fn getQsaNaxKernel(two_seg: bool, comptime range_split: bool) !mlx.mlx_fast_metal_kernel {
    if (!verifyQmmNaxAvailable()) return error.NaxUnavailable;
    const cached = &qsa_nax_kernel_cached[@intFromBool(range_split)][@intFromBool(two_seg)];
    if (cached.*) |kk| return kk;
    const input_names: []const [*:0]const u8 = if (two_seg) &.{ "q", "pk", "pv", "k", "v", "scl", "blocks" } else &.{ "q", "k", "v", "scl", "blocks" };
    const output_names: []const [*:0]const u8 = if (range_split) &.{ "pacc", "pml" } else &.{"out"};
    const in_vec = mlx.mlx_vector_string_new_data(input_names.ptr, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(output_names.ptr, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const name = if (range_split) "msv_qsa_nax_range" else "msv_qsa_nax_precise";
    const header = if (range_split) QSA_NAX_RANGE_HEADER else QSA_NAX_HEADER;
    const split_header = if (range_split) QSA_NAX_RANGE_2SEG_HEADER else QSA_NAX_2SEG_HEADER;
    const kernel = mlx.mlx_fast_metal_kernel_new(
        if (two_seg) name ++ "_2seg" else name,
        in_vec,
        out_vec,
        QSA_NAX_SOURCE,
        if (two_seg) split_header else header,
        false, // K/V are cache views
        false,
    );
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    cached.* = kernel;
    qsa_nax_kernel_builds += 1;
    return kernel;
}

const QsaGatherCfgKey = struct {
    q_shape: ShapeKey,
    h_kv: c_int,
    nsg: c_int,
    bk: c_int,
    ratio: c_int,
    nax: bool,
    pair: bool,
    dtype: mlx.mlx_dtype,
};
var qsa_gather_cfgs = QsaCfgCache(QsaGatherCfgKey, 1){};

/// Block-gathered QSA attention (qwen4_exp prefill): `blocks` is the
/// [B, S, KB] int32 selection, each row ascending with INT_MAX past its
/// count; `ratio` tokens per block. Same envelope as the p256 kernel (hd
/// 256, bf16, q <= k). Null = declined (kill switch, dtype, geometry) — the
/// caller expands the selection to the dense mask arm.
pub fn gatherQsa256(
    s: mlx.mlx_stream,
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    scale: f32,
    blocks: mlx.mlx_array,
    ratio: c_int,
) !?mlx.mlx_array {
    return gatherQsa256Inner(s, q, null, null, k, v, scale, blocks, ratio);
}

/// Two-segment twin of `gatherQsa256`: reads `[0, pL)` from `pk`/`pv` and `[pL, pL + tL)` from `k`/`v`.
pub fn gatherQsa256TwoSeg(
    s: mlx.mlx_stream,
    q: mlx.mlx_array,
    pk: mlx.mlx_array,
    pv: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    scale: f32,
    blocks: mlx.mlx_array,
    ratio: c_int,
) !?mlx.mlx_array {
    return gatherQsa256Inner(s, q, pk, pv, k, v, scale, blocks, ratio);
}

fn gatherQsa256Inner(
    s: mlx.mlx_stream,
    q: mlx.mlx_array,
    pk_opt: ?mlx.mlx_array,
    pv_opt: ?mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    scale: f32,
    blocks: mlx.mlx_array,
    ratio: c_int,
) !?mlx.mlx_array {
    if (!qsaGatherEnabled()) return null;
    if (!mlx.streamIsGpu(s)) return null;
    if (blocks.ctx == null or mlx.mlx_array_ndim(blocks) != 3 or mlx.mlx_array_dtype(blocks) != .int32) return null;
    if (mlx.mlx_array_ndim(q) != 4 or mlx.mlx_array_ndim(k) != 4 or mlx.mlx_array_ndim(v) != 4) return null;
    const qs = mlx.getShape(q);
    const ks = mlx.getShape(k);
    const vs = mlx.getShape(v);
    const bs = mlx.getShape(blocks);
    if (qs[3] != 256 or ks[3] != 256 or vs[3] != 256) return null;
    if (ks[1] <= 0 or @rem(qs[1], ks[1]) != 0) return null;
    const gqa: c_int = @divTrunc(qs[1], ks[1]);
    if (gqa > 64) return null;
    if (ks[2] != vs[2] or ks[1] != vs[1] or ks[0] != qs[0] or vs[0] != qs[0]) return null;
    if (bs[0] != qs[0] or bs[1] != qs[2] or bs[2] <= 0) return null;
    if (ratio <= 0) return null;
    if (mlx.mlx_array_dtype(q) != .bfloat16 or mlx.mlx_array_dtype(k) != .bfloat16 or mlx.mlx_array_dtype(v) != .bfloat16) return null;

    var total_kv: c_int = ks[2];
    const two_seg = pk_opt != null;
    if (two_seg) {
        const pk = pk_opt.?;
        const pv = pv_opt orelse return null;
        if (pk.ctx == null or pv.ctx == null) return null;
        if (mlx.mlx_array_ndim(pk) != 4 or mlx.mlx_array_ndim(pv) != 4) return null;
        if (mlx.mlx_array_dtype(pk) != .bfloat16 or mlx.mlx_array_dtype(pv) != .bfloat16) return null;
        const pks = mlx.getShape(pk);
        if (!std.mem.eql(c_int, pks, mlx.getShape(pv))) return null;
        if (pks[0] != qs[0] or pks[1] != ks[1] or pks[2] <= 0 or pks[3] != 256) return null;
        if (ks[2] <= 0) return null;
        if (!attn256Base16Aligned(pk) or !attn256Base16Aligned(pv)) return null;
        total_kv += pks[2];
    }
    if (total_kv < qs[2]) return null;

    // K/V stage through `uint4` loads in the stock kernel: an unaligned
    // materialized view base reads wrong values; decline and the caller's
    // mask arm runs the same shape (same bar as `fusedSdpa256Impl`).
    if (!attn256Base16Aligned(k) or !attn256Base16Aligned(v)) return null;

    var q_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_c);
    try mlx.check(mlx.mlx_contiguous(&q_c, q, false, s));
    var b_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b_c);
    try mlx.check(mlx.mlx_contiguous(&b_c, blocks, false, s));

    qsaNaxArm();
    const nax_aligned = qsaNaxAligned(q_c, k, v, b_c) and
        (!two_seg or qsaNaxAligned(q_c, pk_opt.?, pv_opt.?, b_c));
    var use_nax = nax_aligned and ratio == QSA_NAX_RATIO and qs[0] == 1 and ks[1] == 2 and bs[2] == QSA_NAX_TOPK and
        qsaNaxEnabled() and qsaNaxEligible(
        mlx.mlx_array_dtype(q),
        mlx.mlx_array_dtype(k),
        mlx.mlx_array_dtype(v),
        qs[3],
        gqa,
        qs[2],
    );
    const kernel = blk: {
        if (use_nax) {
            break :blk getQsaNaxKernel(two_seg, false) catch {
                probeStoreBits(0, 1);
                use_nax = false;
                break :blk getAttnQsa256Kernel(two_seg) catch return null;
            };
        }
        break :blk getAttnQsa256Kernel(two_seg) catch return null;
    };
    const paired = if (use_nax) qsaNaxPaired(gqa) else qsaStockPaired(gqa, bs[2], ratio);
    qsa_gather_used_nax = use_nax;
    qsa_gather_used_pair = paired;
    const one = [_]c_int{1};
    const scl_data = [_]f32{scale};
    const scl = mlx.mlx_array_new_data(&scl_data, &one, 1, .float32);
    defer _ = mlx.mlx_array_free(scl);
    const inputs: []const mlx.mlx_array = if (two_seg) &.{ q_c, pk_opt.?, pv_opt.?, k, v, scl, b_c } else &.{ q_c, k, v, scl, b_c };
    if (use_nax and !qsaNaxRangeFailed()) {
        const r_nsplit = qsaNaxRangeSplitCount(qs[2], total_kv, paired);
        if (r_nsplit > 1) {
            if (qsaNaxRangeSplit(s, inputs, qs, ks[1], gqa, r_nsplit)) |out| {
                const logged = &qsa_nax_range_logged[@intFromBool(two_seg)];
                if (!logged.*) {
                    logged.* = true;
                    log.info("[qsa-gather] engaged: msv_qsa_nax_range{s} (paired, R={d}) S={d} kv={d} blocks={d}\n", .{ if (two_seg) "_2seg" else "", r_nsplit, qs[2], total_kv, bs[2] });
                }
                return out;
            } else |err| {
                if (err == error.OutOfMemory) return err;
                qsaNaxRangeMarkFailed(@errorName(err));
            }
        }
    }
    const nsg = qsaGatherNsg(use_nax, paired, gqa);
    const bk: c_int = if (use_nax) 32 else qsaGatherBk();
    const key = QsaGatherCfgKey{
        .q_shape = ShapeKey.from(qs),
        .h_kv = ks[1],
        .nsg = nsg,
        .bk = bk,
        .ratio = ratio,
        .nax = use_nax,
        .pair = paired,
        .dtype = .bfloat16,
    };
    const cfgs: [1]mlx.mlx_fast_metal_kernel_config = qsa_gather_cfgs.get(key) orelse blk: {
        const config = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(config);
        const o_shape = [_]c_int{ qs[0], qs[1], qs[2], 256 };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &o_shape, 4, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, qsaGatherGroups(qs[2], paired) * 32, ks[1] * nsg, qs[0]));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, 32, nsg, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "T", .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "NSG", nsg));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "BK", bk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "RATIO", ratio));
        if (use_nax) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "GQA", gqa));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "PAIR", @intFromBool(paired)));
        qsa_gather_cfgs.put(key, .{config});
        break :blk .{config};
    };

    const inputs_vec = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    var outputs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, kernel, inputs_vec, cfgs[0], s));
    if (mlx.mlx_vector_array_size(outputs_vec) != 1) return error.MetalKernelBadOutputCount;
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&out, outputs_vec, 0));
    const engaged_bit: u5 = qsaEngagedBit(.prefill_gather, qs[2]) + @as(u5, if (use_nax) 16 else 0);
    if (arms.qsa_engaged_bits.take(engaged_bit)) {
        const tgmem: usize = if (use_nax and paired)
            qsa_nax_pair_tg_bytes
        else if (use_nax)
            2 * 8 * 32 * 4
        else if (paired)
            qsa_pair_tg_bytes
        else
            qsaGatherTileBytes(bk);
        if (use_nax) {
            qsa_gather_engaged_nax += 1;
            log.info("[qsa-gather] engaged: msv_qsa_nax_precise{s} S={d} kv={d} blocks={d} bk={d} tgmem={d}\n", .{ if (paired) " (paired)" else "", qs[2], total_kv, bs[2], bk, tgmem });
        } else {
            qsa_gather_engaged_stock += 1;
            log.info("[qsa-gather] engaged: msv_attn_qsa256{s} S={d} kv={d} blocks={d} bk={d} tgmem={d}\n", .{ if (paired) " (paired)" else "", qs[2], total_kv, bs[2], bk, tgmem });
        }
    }
    return out;
}

fn qsaGatherRowL(p: c_int, kb: c_int, ratio: c_int) c_int {
    const complete: c_int = @divTrunc(p + 1, ratio);
    const sel_len: c_int = @min(complete, kb) * ratio;
    const tail_start: c_int = complete * ratio;
    return sel_len + p + 1 - tail_start;
}

fn qsaGatherRowPos(blk_row: []const i32, vi: c_int, p: c_int, kb: c_int, ratio: c_int) u32 {
    const complete: c_int = @divTrunc(p + 1, ratio);
    const sel_len: c_int = @min(complete, kb) * ratio;
    const tail_start: c_int = complete * ratio;
    if (vi < sel_len) {
        const b: c_int = @divTrunc(vi, ratio);
        return @intCast(blk_row[@intCast(b)] * ratio + (vi - b * ratio));
    }
    return @intCast(tail_start + (vi - sel_len));
}

fn qsaGatherF32Reference(
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    scale: f32,
    blocks: mlx.mlx_array,
    ratio: c_int,
    stream: mlx.mlx_stream,
) !mlx.mlx_array {
    const qs = mlx.getShape(q);
    const ks = mlx.getShape(k);
    const bs = mlx.getShape(blocks);
    const B = qs[0];
    const Hq = qs[1];
    const qL = qs[2];
    const hd = qs[3];
    const Hk = ks[1];
    const kL = ks[2];
    const kb = bs[2];
    const gqa: c_int = @divTrunc(Hq, Hk);
    if (B != 1) return error.ShapeMismatch;
    try mlx.check(mlx.mlx_array_eval(blocks));
    const bp = mlx.mlx_array_data_int32(blocks) orelse return error.InvalidDtype;
    const nq: usize = @intCast(qL);
    const nkb: usize = @intCast(kb);
    var lmax: c_int = 1;
    for (0..nq) |si| {
        const p: c_int = kL - qL + @as(c_int, @intCast(si));
        lmax = @max(lmax, qsaGatherRowL(p, kb, ratio));
    }
    const nl: usize = @intCast(lmax);
    const ta = std.heap.page_allocator;
    const idx = try ta.alloc(u32, nq * nl);
    defer ta.free(idx);
    const vis = try ta.alloc(bool, nq * nl);
    defer ta.free(vis);
    @memset(idx, 0);
    @memset(vis, false);
    for (0..nq) |si| {
        const p: c_int = kL - qL + @as(c_int, @intCast(si));
        const L = qsaGatherRowL(p, kb, ratio);
        const row = bp[si * nkb .. si * nkb + nkb];
        var vi: c_int = 0;
        while (vi < L) : (vi += 1) {
            idx[si * nl + @as(usize, @intCast(vi))] = qsaGatherRowPos(row, vi, p, kb, ratio);
            vis[si * nl + @as(usize, @intCast(vi))] = true;
        }
    }
    const ishape = [_]c_int{ qL, lmax };
    const vshape = [_]c_int{ 1, 1, qL, lmax };
    const idx_arr = mlx.mlx_array_new_data(idx.ptr, &ishape, 2, .uint32);
    defer _ = mlx.mlx_array_free(idx_arr);
    const vis_arr = mlx.mlx_array_new_data(vis.ptr, &vshape, 4, .bool_);
    defer _ = mlx.mlx_array_free(vis_arr);

    var q32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q32);
    var k32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k32);
    var v32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v32);
    try mlx.check(mlx.mlx_astype(&q32, q, .float32, stream));
    try mlx.check(mlx.mlx_astype(&k32, k, .float32, stream));
    try mlx.check(mlx.mlx_astype(&v32, v, .float32, stream));

    var kg = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kg);
    var vg = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(vg);
    try mlx.check(mlx.mlx_take_axis(&kg, k32, idx_arr, 2, stream));
    try mlx.check(mlx.mlx_take_axis(&vg, v32, idx_arr, 2, stream));

    var kge = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kge);
    var vge = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(vge);
    try mlx.check(mlx.mlx_expand_dims(&kge, kg, 2, stream));
    try mlx.check(mlx.mlx_expand_dims(&vge, vg, 2, stream));
    const bcast_shape = [_]c_int{ B, Hk, gqa, qL, lmax, hd };
    var kgb = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kgb);
    var vgb = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(vgb);
    try mlx.check(mlx.mlx_broadcast_to(&kgb, kge, &bcast_shape, 6, stream));
    try mlx.check(mlx.mlx_broadcast_to(&vgb, vge, &bcast_shape, 6, stream));
    const gshape = [_]c_int{ B, Hq, qL, lmax, hd };
    var kgr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kgr);
    var vgr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(vgr);
    try mlx.check(mlx.mlx_reshape(&kgr, kgb, &gshape, 5, stream));
    try mlx.check(mlx.mlx_reshape(&vgr, vgb, &gshape, 5, stream));

    var qe = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(qe);
    try mlx.check(mlx.mlx_expand_dims(&qe, q32, 3, stream));
    var dots = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dots);
    try mlx.check(mlx.mlx_multiply(&dots, qe, kgr, stream));
    var scores_u = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scores_u);
    try mlx.check(mlx.mlx_sum_axis(&scores_u, dots, 4, false, stream));
    const scl = mlx.mlx_array_new_float(scale);
    defer _ = mlx.mlx_array_free(scl);
    var scores = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scores);
    try mlx.check(mlx.mlx_multiply(&scores, scores_u, scl, stream));

    const ninf = mlx.mlx_array_new_float(-std.math.inf(f32));
    defer _ = mlx.mlx_array_free(ninf);
    var masked = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(masked);
    try mlx.check(mlx.mlx_where(&masked, vis_arr, scores, ninf, stream));
    var probs = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(probs);
    try mlx.check(mlx.mlx_softmax_axis(&probs, masked, 3, true, stream));
    var pe = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pe);
    try mlx.check(mlx.mlx_expand_dims(&pe, probs, 4, stream));
    var wv = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wv);
    try mlx.check(mlx.mlx_multiply(&wv, pe, vgr, stream));
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_sum_axis(&out, wv, 3, false, stream));
    return out;
}

// ── tests ──

test "qsa prefill floor: the NAX floor only where the tensor-unit kernel serves, overrides win" {
    defer qsa_nax_override = null;
    defer transformer.qsa_gather_min_kv_override = null;
    qsa_nax_override = false;
    try std.testing.expectEqual(qsaGatherMinKv(), qsaPrefillGatherMinKv());
    qsa_nax_override = true;
    if (qsaNaxOsOk() and verifyQmmNaxAvailable())
        try std.testing.expectEqual(QSA_GATHER_MIN_KV_NAX, qsaPrefillGatherMinKv());
    transformer.qsa_gather_min_kv_override = 5000;
    try std.testing.expectEqual(@as(c_int, 5000), qsaPrefillGatherMinKv());
}

pub fn qsaNaxProbeReset() void {
    qsa_nax_probe_shared.get().store(0, .release);
}

pub fn qsaNaxKernelBuilds() usize {
    return qsa_nax_kernel_builds;
}

/// A QSA-shaped bool mask [1,1,qL,kL]: causal, bottom-right aligned, with a
/// random half of the complete 4-token blocks dropped per row and the row's
/// own tail always visible — the shape `qsaMask` emits.
pub fn attn256QsaMask(rnd: std.Random, qL: c_int, kL: c_int) !mlx.mlx_array {
    const n: usize = @intCast(qL * kL);
    const buf = try std.testing.allocator.alloc(bool, n);
    defer std.testing.allocator.free(buf);
    const q_off = kL - qL;
    for (0..@intCast(qL)) |r| {
        const p: c_int = q_off + @as(c_int, @intCast(r));
        const tail_start: c_int = 4 * @divTrunc(p + 1, 4);
        for (0..@intCast(kL)) |c| {
            const ci: c_int = @intCast(c);
            const blk_vis = (@rem(ci, 4) == 0 and rnd.boolean()) or (@rem(ci, 4) != 0 and buf[r * @as(usize, @intCast(kL)) + c - 1]);
            buf[r * @as(usize, @intCast(kL)) + c] = ci <= p and (ci >= tail_start or blk_vis);
        }
    }
    const shape = [_]c_int{ 1, 1, qL, kL };
    return mlx.mlx_array_new_data(buf.ptr, &shape, 4, .bool_);
}

test "qsaMaskArm: on CUDA the bool mask runs as an additive one, bit-identical to MLX's own conversion" {
    if (!mlx.cudaAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0x5a17);
    const rnd = prng.random();
    for ([_][2]c_int{ .{ 70, 193 }, .{ 256, 1024 }, .{ 872, 7016 } }) |dims| {
        const q_shape = [_]c_int{ 1, 24, dims[0], 256 };
        const kv_shape = [_]c_int{ 1, 2, dims[1], 256 };
        const q = try attn256RandBf16(rnd, &q_shape, s);
        defer _ = mlx.mlx_array_free(q);
        const k = try attn256RandBf16(rnd, &kv_shape, s);
        defer _ = mlx.mlx_array_free(k);
        const v = try attn256RandBf16(rnd, &kv_shape, s);
        defer _ = mlx.mlx_array_free(v);
        const mask = try attn256QsaMask(rnd, dims[0], dims[1]);
        defer _ = mlx.mlx_array_free(mask);
        const got = try qsaMaskArm(s, q, k, v, 1.0 / 16.0, mask);
        defer _ = mlx.mlx_array_free(got);
        var ref = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref);
        try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&ref, q, k, v, 1.0 / 16.0, "array", mask, .{ .ctx = null }, false, s));
        var eq = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(eq);
        try mlx.check(mlx.mlx_array_equal(&eq, got, ref, false, s));
        try mlx.check(mlx.mlx_array_eval(eq));
        var same = false;
        try mlx.check(mlx.mlx_array_item_bool(&same, eq));
        try std.testing.expect(same);
    }
}

/// A sorted qwen4 block selection [1,qL,kb] int32 for rows straddling the
/// "every block fits" boundary (INT_MAX past each row's count), plus the
/// equivalent dense [1,1,qL,kL] mask the composed reference consumes.
pub const QsaBlockFixture = struct {
    blocks: mlx.mlx_array,
    mask: mlx.mlx_array,
    pub fn build(rnd: std.Random, qL: c_int, kL: c_int, kb: c_int, ratio: c_int) !QsaBlockFixture {
        const ta = std.testing.allocator;
        const nq: usize = @intCast(qL);
        const nk: usize = @intCast(kL);
        const nkb: usize = @intCast(kb);
        const blocks = try ta.alloc(i32, nq * nkb);
        defer ta.free(blocks);
        const mask = try ta.alloc(bool, nq * nk);
        defer ta.free(mask);
        const picked = try ta.alloc(bool, @intCast(@divTrunc(kL, ratio) + 1));
        defer ta.free(picked);
        const q_off = kL - qL;
        for (0..nq) |r| {
            const p: c_int = q_off + @as(c_int, @intCast(r));
            const complete: c_int = @divTrunc(p + 1, ratio);
            const count: c_int = @min(complete, kb);
            @memset(picked, false);
            var n: c_int = 0;
            while (n < count) {
                const b: usize = rnd.uintLessThan(usize, @intCast(complete));
                if (picked[b]) continue;
                picked[b] = true;
                n += 1;
            }
            var w: usize = 0;
            for (0..@intCast(complete)) |b| if (picked[b]) {
                blocks[r * nkb + w] = @intCast(b);
                w += 1;
            };
            while (w < nkb) : (w += 1) blocks[r * nkb + w] = std.math.maxInt(i32);
            for (0..nk) |c| {
                const ci: c_int = @intCast(c);
                mask[r * nk + c] = ci <= p and (ci >= complete * ratio or picked[@intCast(@divTrunc(ci, ratio))]);
            }
        }
        const bshape = [_]c_int{ 1, qL, kb };
        const mshape = [_]c_int{ 1, 1, qL, kL };
        return .{
            .blocks = mlx.mlx_array_new_data(blocks.ptr, &bshape, 3, .int32),
            .mask = mlx.mlx_array_new_data(mask.ptr, &mshape, 4, .bool_),
        };
    }
    pub fn deinit(self: *QsaBlockFixture) void {
        _ = mlx.mlx_array_free(self.blocks);
        _ = mlx.mlx_array_free(self.mask);
    }
};

fn qsaNaxAssertNoWorseThanStock(
    stream: mlx.mlx_stream,
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    scale: f32,
    blocks: mlx.mlx_array,
    ratio: c_int,
    floor: f32,
) !void {
    const ref = try qsaGatherF32Reference(q, k, v, scale, blocks, ratio, stream);
    defer _ = mlx.mlx_array_free(ref);
    qsa_nax_override = false;
    const stock = (try gatherQsa256(stream, q, k, v, scale, blocks, ratio)) orelse return error.GatherDeclined;
    defer _ = mlx.mlx_array_free(stock);
    qsa_nax_override = true;
    const nax = (try gatherQsa256(stream, q, k, v, scale, blocks, ratio)) orelse return error.GatherDeclined;
    defer _ = mlx.mlx_array_free(nax);
    try std.testing.expect(qsa_gather_used_nax);
    const max_stock = try attn256MaxDiff(stock, ref, stream);
    const max_nax = try attn256MaxDiff(nax, ref, stream);
    std.debug.print("max_stock={e} max_nax={e} floor={e} bar={e}\n", .{ max_stock, max_nax, floor, @max(1.5 * max_stock, floor) });
    try std.testing.expect(max_nax <= @max(1.5 * max_stock, floor));
}

fn qsaBoostLastTileK(
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    blocks: mlx.mlx_array,
    ratio: c_int,
    stream: mlx.mlx_stream,
) !mlx.mlx_array {
    const qs = mlx.getShape(q);
    const ks = mlx.getShape(k);
    const bs = mlx.getShape(blocks);
    const Hq = qs[1];
    const qL = qs[2];
    const hd = qs[3];
    const Hk = ks[1];
    const kL = ks[2];
    const kb = bs[2];
    const gqa: c_int = @divTrunc(Hq, Hk);
    var qc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(qc);
    var kc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kc);
    try mlx.check(mlx.mlx_contiguous(&qc, q, false, stream));
    try mlx.check(mlx.mlx_contiguous(&kc, k, false, stream));
    var q32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q32);
    var k32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k32);
    try mlx.check(mlx.mlx_astype(&q32, qc, .float32, stream));
    try mlx.check(mlx.mlx_astype(&k32, kc, .float32, stream));
    try mlx.check(mlx.mlx_array_eval(q32));
    try mlx.check(mlx.mlx_array_eval(k32));
    try mlx.check(mlx.mlx_array_eval(blocks));
    const qp = mlx.mlx_array_data_float32(q32) orelse return error.InvalidDtype;
    const kp = mlx.mlx_array_data_float32(k32) orelse return error.InvalidDtype;
    const bp = mlx.mlx_array_data_int32(blocks) orelse return error.InvalidDtype;
    const nq: usize = @intCast(qL);
    const nkv: usize = @intCast(kL);
    const nd: usize = @intCast(hd);
    const nkb: usize = @intCast(kb);
    const nhk: usize = @intCast(Hk);
    const buf = try std.testing.allocator.alloc(f32, nhk * nkv * nd);
    defer std.testing.allocator.free(buf);
    @memcpy(buf, kp[0 .. nhk * nkv * nd]);
    const bk_tile: c_int = 32;
    for (0..nq) |si| {
        const p: c_int = kL - qL + @as(c_int, @intCast(si));
        const L = qsaGatherRowL(p, kb, ratio);
        const t0: c_int = L - @min(bk_tile, L);
        const row = bp[si * nkb .. si * nkb + nkb];
        var hk: usize = 0;
        while (hk < nhk) : (hk += 1) {
            const h: usize = hk * @as(usize, @intCast(gqa));
            const qbase = (h * nq + si) * nd;
            var vi: c_int = t0;
            while (vi < L) : (vi += 1) {
                const pos: usize = @intCast(qsaGatherRowPos(row, vi, p, kb, ratio));
                const kbase = (hk * nkv + pos) * nd;
                for (0..nd) |d| buf[kbase + d] += 40.0 * qp[qbase + d];
            }
        }
    }
    const kshape = [_]c_int{ 1, Hk, kL, hd };
    const k_host = mlx.mlx_array_new_data(buf.ptr, &kshape, 4, .float32);
    defer _ = mlx.mlx_array_free(k_host);
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&out, k_host, .bfloat16, stream));
    return out;
}

test "qsaNaxOsSupported: cooperative input tensors require macOS 26.3" {
    try std.testing.expect(!qsaNaxOsSupported("26.2"));
    try std.testing.expect(qsaNaxOsSupported("26.3"));
    try std.testing.expect(qsaNaxOsSupported("26.5"));
    try std.testing.expect(!qsaNaxOsSupported(""));
}

test "qsaNaxEligible: kernel predicate names gqa 8..16, hd 256, q_len>=16, bf16, NAX, macOS 26.3" {
    const dt_bf16 = mlx.mlx_dtype.bfloat16;
    const dt_f32 = mlx.mlx_dtype.float32;
    try std.testing.expect(qsaNaxEligibleFrom(true, "26.3", dt_bf16, dt_bf16, dt_bf16, 256, 12, 16));
    try std.testing.expect(qsaNaxEligibleFrom(true, "26.5", dt_bf16, dt_bf16, dt_bf16, 256, 12, 40));
    try std.testing.expect(!qsaNaxEligibleFrom(false, "26.3", dt_bf16, dt_bf16, dt_bf16, 256, 12, 16));
    try std.testing.expect(!qsaNaxEligibleFrom(true, "26.2", dt_bf16, dt_bf16, dt_bf16, 256, 12, 16));
    try std.testing.expect(!qsaNaxEligibleFrom(true, "", dt_bf16, dt_bf16, dt_bf16, 256, 12, 16));
    try std.testing.expect(!qsaNaxEligibleFrom(true, "26.3", dt_f32, dt_bf16, dt_bf16, 256, 12, 16));
    try std.testing.expect(!qsaNaxEligibleFrom(true, "26.3", dt_bf16, dt_f32, dt_bf16, 256, 12, 16));
    try std.testing.expect(!qsaNaxEligibleFrom(true, "26.3", dt_bf16, dt_bf16, dt_f32, 256, 12, 16));
    try std.testing.expect(!qsaNaxEligibleFrom(true, "26.3", dt_bf16, dt_bf16, dt_bf16, 128, 12, 16));
    try std.testing.expect(qsaNaxEligibleFrom(true, "26.3", dt_bf16, dt_bf16, dt_bf16, 256, 8, 16));
    try std.testing.expect(qsaNaxEligibleFrom(true, "26.3", dt_bf16, dt_bf16, dt_bf16, 256, 16, 16));
    try std.testing.expect(!qsaNaxEligibleFrom(true, "26.3", dt_bf16, dt_bf16, dt_bf16, 256, 7, 16));
    try std.testing.expect(!qsaNaxEligibleFrom(true, "26.3", dt_bf16, dt_bf16, dt_bf16, 256, 17, 16));
    try std.testing.expect(!qsaNaxEligibleFrom(true, "26.3", dt_bf16, dt_bf16, dt_bf16, 256, 12, 15));
    try std.testing.expect(!qsaNaxEligibleFrom(true, "26.3", dt_bf16, dt_bf16, dt_bf16, 256, 12, 1));
}

test "gatherQsa256 NAX: precise sparse attention and stock fallback" {
    if (!verifyQmmNaxAvailable()) return error.SkipZigTest;
    if (!qsaNaxOsOk()) return error.SkipZigTest;
    qsa_nax_override = true;
    defer qsa_nax_override = null;
    if (!qsaNaxEnabled()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    transformer.qsa_gather_override = true;
    defer transformer.qsa_gather_override = null;
    defer qsa_gather_bk_override = null;
    var prng = std.Random.DefaultPrng.init(0x9a7e);
    const rnd = prng.random();

    // Early rows have fewer visible blocks than the selection capacity.
    const qL: c_int = 40;
    const kL: c_int = 101;
    const kb: c_int = 512;
    const q_shape = [_]c_int{ 1, 24, qL, 256 };
    const kv_shape = [_]c_int{ 1, 2, kL, 256 };
    const q = try attn256RandBf16(rnd, &q_shape, s);
    defer _ = mlx.mlx_array_free(q);
    const k = try attn256RandBf16(rnd, &kv_shape, s);
    defer _ = mlx.mlx_array_free(k);
    const v = try attn256RandBf16(rnd, &kv_shape, s);
    defer _ = mlx.mlx_array_free(v);
    var fx = try QsaBlockFixture.build(rnd, qL, kL, kb, 4);
    defer fx.deinit();
    const scale: f32 = 1.0 / 16.0;

    const ref = try attn256Reference(q, k, v, scale, "array", fx.mask, s);
    defer _ = mlx.mlx_array_free(ref);
    for ([_]bool{ false, true }) |enabled| {
        qsa_nax_override = enabled;
        const out = (try gatherQsa256(s, q, k, v, scale, fx.blocks, 4)) orelse return error.GatherDeclined;
        defer _ = mlx.mlx_array_free(out);
        try std.testing.expect(try attn256MaxDiff(out, ref, s) < 0.005);
    }
    try std.testing.expect(qsa_gather_used_nax);
    var smaller = try QsaBlockFixture.build(rnd, qL, kL, 6, 4);
    defer smaller.deinit();
    const fallback = (try gatherQsa256(s, q, k, v, scale, smaller.blocks, 4)) orelse return error.GatherDeclined;
    defer _ = mlx.mlx_array_free(fallback);
    try std.testing.expect(!qsa_gather_used_nax);
}

test "gatherQsa256: a last-axis slice with an unaligned base declines and reads the same shape as the fallback" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    // The stock `msv_attn_qsa256` kernel stages K/V in `uint4` loads. A
    // `[3,259)` slice of a padded `[1,2,101,264]` cache has a 16-byte row
    // stride (264) but a 6-byte base, so the loads read wrong values. The
    // gate must decline it and the caller's fallback (`qsaMaskArm`) must
    // serve the same shape. `[0,256)` is the aligned twin: it keeps the
    // stock kernel.
    const s = mlx.gpuStream();
    transformer.qsa_gather_override = true;
    defer transformer.qsa_gather_override = null;
    qsa_nax_override = false;
    defer qsa_nax_override = null;
    defer qsa_gather_bk_override = null;
    var prng = std.Random.DefaultPrng.init(0x0FF_5E7);
    const rnd = prng.random();

    const qL: c_int = 40;
    const kL: c_int = 101;
    const kb: c_int = 512;
    const q = try attn256RandBf16(rnd, &[_]c_int{ 1, 24, qL, 256 }, s);
    defer _ = mlx.mlx_array_free(q);
    const k_pad = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, kL, 264 }, s);
    defer _ = mlx.mlx_array_free(k_pad);
    const v_pad = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, kL, 264 }, s);
    defer _ = mlx.mlx_array_free(v_pad);
    try mlx.check(mlx.mlx_array_eval(k_pad));
    try mlx.check(mlx.mlx_array_eval(v_pad));
    var fx = try QsaBlockFixture.build(rnd, qL, kL, kb, 4);
    defer fx.deinit();
    const scale: f32 = 1.0 / 16.0;

    const k = try attn256SliceLastDim(k_pad, 3, s);
    defer _ = mlx.mlx_array_free(k);
    const v = try attn256SliceLastDim(v_pad, 3, s);
    defer _ = mlx.mlx_array_free(v);

    // The unaligned view must not reach the kernel; the fallback arm reads
    // the same shape and matches the composed reference within the
    // neighboring tests' bar.
    try std.testing.expect((try gatherQsa256(s, q, k, v, scale, fx.blocks, 4)) == null);
    const ref = try attn256Reference(q, k, v, scale, "array", fx.mask, s);
    defer _ = mlx.mlx_array_free(ref);
    const arm = try qsaMaskArm(s, q, k, v, scale, fx.mask);
    defer _ = mlx.mlx_array_free(arm);
    try std.testing.expect(try attn256MaxDiff(arm, ref, s) < 0.005);

    // An aligned twin keeps the stock (non-NAX) fast path.
    if (!mlx.metalKernelsAvailable()) return;
    const k_al = try attn256SliceLastDim(k_pad, 0, s);
    defer _ = mlx.mlx_array_free(k_al);
    const v_al = try attn256SliceLastDim(v_pad, 0, s);
    defer _ = mlx.mlx_array_free(v_al);
    const fast = (try gatherQsa256(s, q, k_al, v_al, scale, fx.blocks, 4)) orelse return error.GatherDeclined;
    defer _ = mlx.mlx_array_free(fast);
    try std.testing.expect(!qsa_gather_used_nax);
    const ref_al = try attn256Reference(q, k_al, v_al, scale, "array", fx.mask, s);
    defer _ = mlx.mlx_array_free(ref_al);
    try std.testing.expect(try attn256MaxDiff(fast, ref_al, s) < 0.005);
}

test "gatherQsa256 NAX: max error vs f32 gather-softmax is at most 1.5x stock" {
    if (!verifyQmmNaxAvailable()) return error.SkipZigTest;
    if (!qsaNaxOsOk()) return error.SkipZigTest;
    qsa_nax_override = true;
    defer qsa_nax_override = null;
    if (!qsaNaxEnabled()) return error.SkipZigTest;
    try std.testing.expect(qsaNaxEligibleFrom(true, "26.3", .bfloat16, .bfloat16, .bfloat16, 256, 12, 40));
    const s = mlx.gpuStream();
    transformer.qsa_gather_override = true;
    defer transformer.qsa_gather_override = null;
    var prng = std.Random.DefaultPrng.init(0x51a2);
    const rnd = prng.random();
    const qL: c_int = 40;
    const kL: c_int = 101;
    const kb: c_int = 512;
    const q_shape = [_]c_int{ 1, 24, qL, 256 };
    const kv_shape = [_]c_int{ 1, 2, kL, 256 };
    const q = try attn256RandBf16(rnd, &q_shape, s);
    defer _ = mlx.mlx_array_free(q);
    const k = try attn256RandBf16(rnd, &kv_shape, s);
    defer _ = mlx.mlx_array_free(k);
    const v = try attn256RandBf16(rnd, &kv_shape, s);
    defer _ = mlx.mlx_array_free(v);
    var fx = try QsaBlockFixture.build(rnd, qL, kL, kb, 4);
    defer fx.deinit();
    const scale: f32 = 1.0 / 16.0;
    try qsaNaxAssertNoWorseThanStock(s, q, k, v, scale, fx.blocks, 4, 4.9e-4);
}

test "gatherQsa256 NAX: online softmax rescale across 32-key tiles vs f32 gather-softmax" {
    if (!verifyQmmNaxAvailable()) return error.SkipZigTest;
    if (!qsaNaxOsOk()) return error.SkipZigTest;
    qsa_nax_override = true;
    defer qsa_nax_override = null;
    if (!qsaNaxEnabled()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    transformer.qsa_gather_override = true;
    defer transformer.qsa_gather_override = null;
    var prng = std.Random.DefaultPrng.init(0xc0ff);
    const rnd = prng.random();
    const qL: c_int = 40;
    const kL: c_int = 203;
    const kb: c_int = 512;
    const q_shape = [_]c_int{ 1, 24, qL, 256 };
    const kv_shape = [_]c_int{ 1, 2, kL, 256 };
    const q = try attn256RandBf16(rnd, &q_shape, s);
    defer _ = mlx.mlx_array_free(q);
    const k0 = try attn256RandBf16(rnd, &kv_shape, s);
    defer _ = mlx.mlx_array_free(k0);
    const v = try attn256RandBf16(rnd, &kv_shape, s);
    defer _ = mlx.mlx_array_free(v);
    var fx = try QsaBlockFixture.build(rnd, qL, kL, kb, 4);
    defer fx.deinit();
    const k = try qsaBoostLastTileK(q, k0, fx.blocks, 4, s);
    defer _ = mlx.mlx_array_free(k);
    const scale: f32 = 1.0 / 16.0;
    try qsaNaxAssertNoWorseThanStock(s, q, k, v, scale, fx.blocks, 4, 4.9e-4);
}

test "gatherQsa256 NAX: top-512 selection and partial causal tail vs f32 gather-softmax" {
    if (!verifyQmmNaxAvailable() or !qsaNaxOsOk()) return error.SkipZigTest;
    const saved_nax = qsa_nax_override;
    qsa_nax_override = true;
    defer qsa_nax_override = saved_nax;
    if (!qsaNaxEnabled()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    transformer.qsa_gather_override = true;
    defer transformer.qsa_gather_override = null;
    var prng = std.Random.DefaultPrng.init(0x4020);
    const rnd = prng.random();
    const qL: c_int = 16;
    const kb: c_int = 512;
    const qshape = [_]c_int{ 1, 24, qL, 256 };
    const q = try attn256RandBf16(rnd, &qshape, s);
    defer _ = mlx.mlx_array_free(q);
    for ([_]c_int{ 2053, 2153 }) |kL| {
        const kvshape = [_]c_int{ 1, 2, kL, 256 };
        const k = try attn256RandBf16(rnd, &kvshape, s);
        defer _ = mlx.mlx_array_free(k);
        const v = try attn256RandBf16(rnd, &kvshape, s);
        defer _ = mlx.mlx_array_free(v);
        var fx = try QsaBlockFixture.build(rnd, qL, kL, kb, 4);
        defer fx.deinit();
        try qsaNaxAssertNoWorseThanStock(s, q, k, v, 1.0 / 16.0, fx.blocks, 4, 4.9e-4);
    }
}

test "gatherQsa256 NAX: Qwen4's 16 heads pair two tokens a tile, odd counts and deep picks no worse than stock" {
    if (!verifyQmmNaxAvailable() or !qsaNaxOsOk()) return error.SkipZigTest;
    const saved_nax = qsa_nax_override;
    qsa_nax_override = true;
    defer qsa_nax_override = saved_nax;
    if (!qsaNaxEnabled()) return error.SkipZigTest;
    try std.testing.expect(qsaNaxPaired(8) and !qsaNaxPaired(12));
    try std.testing.expectEqual(@as(c_int, 21), qsaGatherGroups(41, true));
    const s = mlx.gpuStream();
    transformer.qsa_gather_override = true;
    defer transformer.qsa_gather_override = null;
    var prng = std.Random.DefaultPrng.init(0x9a1e);
    const rnd = prng.random();
    const kb: c_int = 512;
    for ([_][2]c_int{ .{ 41, 101 }, .{ 16, 2153 }, .{ 17, 8192 } }) |dims| {
        const qL = dims[0];
        const kL = dims[1];
        const q = try attn256RandBf16(rnd, &[_]c_int{ 1, 16, qL, 256 }, s);
        defer _ = mlx.mlx_array_free(q);
        const k = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, kL, 256 }, s);
        defer _ = mlx.mlx_array_free(k);
        const v = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, kL, 256 }, s);
        defer _ = mlx.mlx_array_free(v);
        var fx = try QsaBlockFixture.build(rnd, qL, kL, kb, 4);
        defer fx.deinit();
        try qsaNaxAssertNoWorseThanStock(s, q, k, v, 1.0 / 16.0, fx.blocks, 4, 4.9e-4);
        try std.testing.expect(qsa_gather_used_pair);
    }
}

test "gatherQsa256: Qwen4's 16 heads pair two queries a stock threadgroup, no worse than one query a threadgroup" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    try std.testing.expect(qsaStockPaired(8, 512, 4) and !qsaStockPaired(12, 512, 4) and !qsaStockPaired(8, 256, 4));
    transformer.qsa_gather_override = true;
    defer transformer.qsa_gather_override = null;
    const saved_nax = qsa_nax_override;
    const saved_pair = qsa_pair_override;
    defer {
        qsa_nax_override = saved_nax;
        qsa_pair_override = saved_pair;
    }
    qsa_nax_override = false;
    var prng = std.Random.DefaultPrng.init(0x9a1f);
    const rnd = prng.random();
    // Every block visible to both (101 keys), an odd count's last query alone, full selections overlapping little
    // (8192 keys), and a pair whose first query has no tail keys while its second has one.
    for ([_][2]c_int{ .{ 41, 101 }, .{ 16, 2153 }, .{ 17, 8192 }, .{ 2, 2057 } }) |dims| {
        const qL = dims[0];
        const kL = dims[1];
        const q = try attn256RandBf16(rnd, &[_]c_int{ 1, 16, qL, 256 }, s);
        defer _ = mlx.mlx_array_free(q);
        const k = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, kL, 256 }, s);
        defer _ = mlx.mlx_array_free(k);
        const v = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, kL, 256 }, s);
        defer _ = mlx.mlx_array_free(v);
        var fx = try QsaBlockFixture.build(rnd, qL, kL, 512, 4);
        defer fx.deinit();
        const ref = try qsaGatherF32Reference(q, k, v, 1.0 / 16.0, fx.blocks, 4, s);
        defer _ = mlx.mlx_array_free(ref);
        qsa_pair_override = false;
        const single = (try gatherQsa256(s, q, k, v, 1.0 / 16.0, fx.blocks, 4)) orelse return error.GatherDeclined;
        defer _ = mlx.mlx_array_free(single);
        try std.testing.expect(!qsa_gather_used_pair);
        qsa_pair_override = true;
        const paired = (try gatherQsa256(s, q, k, v, 1.0 / 16.0, fx.blocks, 4)) orelse return error.GatherDeclined;
        defer _ = mlx.mlx_array_free(paired);
        try std.testing.expect(qsa_gather_used_pair and !qsa_gather_used_nax);
        const max_single = try attn256MaxDiff(single, ref, s);
        const max_pair = try attn256MaxDiff(paired, ref, s);
        try std.testing.expect(max_pair <= @max(1.5 * max_single, 4.9e-4));
    }
}

test "gatherQsa256 stock paired: unselected non-finite values stay masked" {
    try expectPairedGatherMasksValues(false);
}

test "gatherQsa256 NAX paired: unselected non-finite values stay masked" {
    try expectPairedGatherMasksValues(true);
}

fn expectPairedGatherMasksValues(comptime nax: bool) !void {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    if (nax and (!verifyQmmNaxAvailable() or !qsaNaxOsOk())) return error.SkipZigTest;
    const saved_gather = transformer.qsa_gather_override;
    const saved_nax = qsa_nax_override;
    const saved_pair = qsa_pair_override;
    const probe = qsa_nax_probe_shared.get();
    const saved_probe = probe.load(.acquire);
    defer {
        transformer.qsa_gather_override = saved_gather;
        qsa_nax_override = saved_nax;
        qsa_pair_override = saved_pair;
        probe.store(saved_probe, .release);
    }
    transformer.qsa_gather_override = true;
    qsa_nax_override = nax;
    qsa_pair_override = true;
    if (nax) qsaNaxProbeReset();
    const qL = if (nax) 16 else 2;
    const kL = if (nax) 2128 else 2100;
    const topk: usize = @intCast(QSA_NAX_TOPK);
    var blocks: [qL * topk]i32 = undefined;
    for (&blocks, 0..) |*b, i| b.* = @intCast(i % topk + 12 * (i / topk % 2));
    const blk = mlx.mlx_array_new_data(&blocks, &[_]c_int{ 1, qL, QSA_NAX_TOPK }, 3, .int32);
    defer _ = mlx.mlx_array_free(blk);
    var prng = std.Random.DefaultPrng.init(0x51c);
    const rnd = prng.random();
    const q = try attn256RandBf16(rnd, &[_]c_int{ 1, 16, qL, 256 }, s);
    defer _ = mlx.mlx_array_free(q);
    const k = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, kL, 256 }, s);
    defer _ = mlx.mlx_array_free(k);
    const vh = try std.testing.allocator.alloc(f32, 2 * kL * 256);
    defer std.testing.allocator.free(vh);
    for (vh) |*x| x.* = rnd.float(f32) - 0.5;
    // Key 1 belongs to even queries; key 2094 belongs to odd queries.
    const even_dim: usize = 5;
    const odd_dim: usize = 133;
    vh[1 * 256 + even_dim] = std.math.inf(f32);
    vh[2094 * 256 + odd_dim] = std.math.nan(f32);
    vh[(kL - 1) * 256 + 149] = std.math.nan(f32);
    const v32 = mlx.mlx_array_new_data(vh.ptr, &[_]c_int{ 1, 2, kL, 256 }, 4, .float32);
    defer _ = mlx.mlx_array_free(v32);
    var v = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v);
    try mlx.check(mlx.mlx_astype(&v, v32, .bfloat16, s));
    const out = (try gatherQsa256(s, q, k, v, 1.0 / 16.0, blk, 4)) orelse return error.GatherDeclined;
    defer _ = mlx.mlx_array_free(out);
    try std.testing.expect(qsa_gather_used_pair);
    try std.testing.expectEqual(nax, qsa_gather_used_nax);
    var o32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(o32);
    try mlx.check(mlx.mlx_astype(&o32, out, .float32, s));
    try mlx.check(mlx.mlx_array_eval(o32));
    const o = mlx.mlx_array_data_float32(o32) orelse return error.InvalidDtype;
    // Each non-finite value must reach only the queries that selected it.
    for (0..16) |h| for (0..qL) |t| for (0..256) |d| {
        const selected = h < 8 and d == (if (t % 2 == 0) even_dim else odd_dim);
        try std.testing.expectEqual(!selected, std.math.isFinite(o[(h * qL + t) * 256 + d]));
    };
}

test "gatherQsa256 NAX: probe failure latches stock gather bit-identical to the stock arm" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    transformer.qsa_gather_override = true;
    defer transformer.qsa_gather_override = null;
    const saved_nax = qsa_nax_override;
    const saved_fail = qsa_nax_probe_fail_override;
    defer {
        qsa_nax_override = saved_nax;
        qsa_nax_probe_fail_override = saved_fail;
        qsaNaxProbeReset();
    }
    var prng = std.Random.DefaultPrng.init(0xa11);
    const rnd = prng.random();
    const qL: c_int = 16;
    const kL: c_int = 16;
    const kb: c_int = 512;
    const q_shape = [_]c_int{ 1, 24, qL, 256 };
    const kv_shape = [_]c_int{ 1, 2, kL, 256 };
    const q = try attn256RandBf16(rnd, &q_shape, s);
    defer _ = mlx.mlx_array_free(q);
    const k = try attn256RandBf16(rnd, &kv_shape, s);
    defer _ = mlx.mlx_array_free(k);
    const v = try attn256RandBf16(rnd, &kv_shape, s);
    defer _ = mlx.mlx_array_free(v);
    var fx = try QsaBlockFixture.build(rnd, qL, kL, kb, 4);
    defer fx.deinit();
    const scale: f32 = 1.0 / 16.0;
    qsa_nax_override = false;
    const stock = (try gatherQsa256(s, q, k, v, scale, fx.blocks, 4)) orelse return error.GatherDeclined;
    defer _ = mlx.mlx_array_free(stock);
    qsa_nax_probe_fail_override = true;
    qsaNaxProbeReset();
    qsa_nax_override = true;
    const fallback = (try gatherQsa256(s, q, k, v, scale, fx.blocks, 4)) orelse return error.GatherDeclined;
    defer _ = mlx.mlx_array_free(fallback);
    try std.testing.expect(!qsa_gather_used_nax);
    try std.testing.expectEqual(@as(f32, 0), try attn256MaxDiff(stock, fallback, s));
}

test "gatherQsa256 NAX: a probe mismatch latches the stock gather" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    if (!verifyQmmNaxAvailable()) return error.SkipZigTest;
    if (!qsaNaxOsOk()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    transformer.qsa_gather_override = true;
    defer transformer.qsa_gather_override = null;
    const saved_nax = qsa_nax_override;
    const saved_fail = qsa_nax_probe_fail_override;
    const saved_flip = qsa_nax_probe_flip_override;
    defer {
        qsa_nax_override = saved_nax;
        qsa_nax_probe_fail_override = saved_fail;
        qsa_nax_probe_flip_override = saved_flip;
        qsaNaxProbeReset();
    }
    var prng = std.Random.DefaultPrng.init(0xa11);
    const rnd = prng.random();
    const qL: c_int = 16;
    const kL: c_int = 16;
    const kb: c_int = 512;
    const q_shape = [_]c_int{ 1, 24, qL, 256 };
    const kv_shape = [_]c_int{ 1, 2, kL, 256 };
    const q = try attn256RandBf16(rnd, &q_shape, s);
    defer _ = mlx.mlx_array_free(q);
    const k = try attn256RandBf16(rnd, &kv_shape, s);
    defer _ = mlx.mlx_array_free(k);
    const v = try attn256RandBf16(rnd, &kv_shape, s);
    defer _ = mlx.mlx_array_free(v);
    var fx = try QsaBlockFixture.build(rnd, qL, kL, kb, 4);
    defer fx.deinit();
    const scale: f32 = 1.0 / 16.0;
    qsa_nax_override = false;
    const stock = (try gatherQsa256(s, q, k, v, scale, fx.blocks, 4)) orelse return error.GatherDeclined;
    defer _ = mlx.mlx_array_free(stock);
    qsa_nax_probe_fail_override = false;
    qsa_nax_probe_flip_override = true;
    qsaNaxProbeReset();
    qsa_nax_override = true;
    const fallback = (try gatherQsa256(s, q, k, v, scale, fx.blocks, 4)) orelse return error.GatherDeclined;
    defer _ = mlx.mlx_array_free(fallback);
    try std.testing.expect(qsaNaxProbeFailed());
    try std.testing.expect(!qsa_gather_used_nax);
    try std.testing.expectEqual(@as(f32, 0), try attn256MaxDiff(stock, fallback, s));
}

test "gatherQsa256 NAX: probe passes on this machine" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    if (!verifyQmmNaxAvailable()) return error.SkipZigTest;
    if (!qsaNaxOsOk()) return error.SkipZigTest;
    const saved_nax = qsa_nax_override;
    const saved_fail = qsa_nax_probe_fail_override;
    const saved_flip = qsa_nax_probe_flip_override;
    defer {
        qsa_nax_override = saved_nax;
        qsa_nax_probe_fail_override = saved_fail;
        qsa_nax_probe_flip_override = saved_flip;
        qsaNaxProbeReset();
    }
    qsa_nax_probe_fail_override = false;
    qsa_nax_probe_flip_override = false;
    qsa_nax_override = true;
    qsaNaxProbeReset();
    qsaNaxArm();
    try std.testing.expect(!qsaNaxProbeFailed());
    try std.testing.expect(qsaNaxEnabled());
}

test "gatherQsa256 NAX: latch is consulted before NAX kernel construction" {
    const saved_fail = qsa_nax_probe_fail_override;
    const saved_nax = qsa_nax_override;
    defer {
        qsa_nax_probe_fail_override = saved_fail;
        qsa_nax_override = saved_nax;
        qsaNaxProbeReset();
    }
    qsa_nax_probe_fail_override = true;
    qsaNaxProbeReset();
    qsaNaxArm();
    try std.testing.expect(qsaNaxProbeFailed());
    try std.testing.expect(!qsaNaxEnabled());
    const builds = qsaNaxKernelBuilds();
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return;
    const s = mlx.gpuStream();
    transformer.qsa_gather_override = true;
    defer transformer.qsa_gather_override = null;
    qsa_nax_override = true;
    var prng = std.Random.DefaultPrng.init(0xb0);
    const rnd = prng.random();
    const qL: c_int = 16;
    const q_shape = [_]c_int{ 1, 24, qL, 256 };
    const kv_shape = [_]c_int{ 1, 2, qL, 256 };
    const q = try attn256RandBf16(rnd, &q_shape, s);
    defer _ = mlx.mlx_array_free(q);
    const k = try attn256RandBf16(rnd, &kv_shape, s);
    defer _ = mlx.mlx_array_free(k);
    const v = try attn256RandBf16(rnd, &kv_shape, s);
    defer _ = mlx.mlx_array_free(v);
    var fx = try QsaBlockFixture.build(rnd, qL, qL, 512, 4);
    defer fx.deinit();
    const out = (try gatherQsa256(s, q, k, v, 1.0 / 16.0, fx.blocks, 4)) orelse return error.GatherDeclined;
    defer _ = mlx.mlx_array_free(out);
    try std.testing.expect(!qsa_gather_used_nax);
    try std.testing.expectEqual(builds, qsaNaxKernelBuilds());
}

test "gatherQsa256: declines a non-GPU stream before kernel selection" {
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    try std.testing.expect(!mlx.streamIsGpu(cpu));
    transformer.qsa_gather_override = true;
    defer transformer.qsa_gather_override = null;
    var prng = std.Random.DefaultPrng.init(0xc0);
    const rnd = prng.random();
    const qL: c_int = 16;
    const q_shape = [_]c_int{ 1, 24, qL, 256 };
    const kv_shape = [_]c_int{ 1, 2, qL, 256 };
    const q = try attn256RandBf16(rnd, &q_shape, cpu);
    defer _ = mlx.mlx_array_free(q);
    const k = try attn256RandBf16(rnd, &kv_shape, cpu);
    defer _ = mlx.mlx_array_free(k);
    const v = try attn256RandBf16(rnd, &kv_shape, cpu);
    defer _ = mlx.mlx_array_free(v);
    var fx = try QsaBlockFixture.build(rnd, qL, qL, 4, 4);
    defer fx.deinit();
    try std.testing.expect((try gatherQsa256(cpu, q, k, v, 1.0 / 16.0, fx.blocks, 4)) == null);
}

test "gatherQsa256: stock then NAX each fire one engaged line" {
    if (!verifyQmmNaxAvailable()) return error.SkipZigTest;
    if (!qsaNaxOsOk()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    transformer.qsa_gather_override = true;
    defer transformer.qsa_gather_override = null;
    const saved_nax = qsa_nax_override;
    defer qsa_nax_override = saved_nax;
    arms.qsa_engaged_bits.reset();
    qsa_gather_engaged_stock = 0;
    qsa_gather_engaged_nax = 0;
    var prng = std.Random.DefaultPrng.init(0xd0);
    const rnd = prng.random();
    const qL: c_int = 16;
    const q_shape = [_]c_int{ 1, 24, qL, 256 };
    const kv_shape = [_]c_int{ 1, 2, qL, 256 };
    const q = try attn256RandBf16(rnd, &q_shape, s);
    defer _ = mlx.mlx_array_free(q);
    const k = try attn256RandBf16(rnd, &kv_shape, s);
    defer _ = mlx.mlx_array_free(k);
    const v = try attn256RandBf16(rnd, &kv_shape, s);
    defer _ = mlx.mlx_array_free(v);
    var fx = try QsaBlockFixture.build(rnd, qL, qL, 512, 4);
    defer fx.deinit();
    const scale: f32 = 1.0 / 16.0;
    qsa_nax_override = false;
    const a = (try gatherQsa256(s, q, k, v, scale, fx.blocks, 4)) orelse return error.GatherDeclined;
    defer _ = mlx.mlx_array_free(a);
    qsa_nax_override = true;
    qsa_nax_probe_fail_override = false;
    qsaNaxProbeReset();
    const b = (try gatherQsa256(s, q, k, v, scale, fx.blocks, 4)) orelse return error.GatherDeclined;
    defer _ = mlx.mlx_array_free(b);
    try std.testing.expectEqual(@as(u32, 1), qsa_gather_engaged_stock);
    try std.testing.expectEqual(@as(u32, 1), qsa_gather_engaged_nax);
}

test "gatherQsa256: block-gathered QSA parity vs composed 'array' SDPA over the expanded mask (gqa 12, sentinel rows, 16/32 key tiles)" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    transformer.qsa_gather_override = true;
    defer transformer.qsa_gather_override = null;
    qsa_nax_override = false;
    defer qsa_nax_override = null;
    defer qsa_gather_bk_override = null;
    var prng = std.Random.DefaultPrng.init(0x9a7e);
    const rnd = prng.random();

    // qwen4_exp geometry (24/2 heads, hd 256, ratio 4) with a tiny block
    // budget so the chunk's rows cross from "every block fits" to top-k.
    const qL: c_int = 40;
    const kL: c_int = 101;
    const kb: c_int = 6;
    const q_shape = [_]c_int{ 1, 24, qL, 256 };
    const kv_shape = [_]c_int{ 1, 2, kL, 256 };
    const q = try attn256RandBf16(rnd, &q_shape, s);
    defer _ = mlx.mlx_array_free(q);
    const k = try attn256RandBf16(rnd, &kv_shape, s);
    defer _ = mlx.mlx_array_free(k);
    const v = try attn256RandBf16(rnd, &kv_shape, s);
    defer _ = mlx.mlx_array_free(v);
    var fx = try QsaBlockFixture.build(rnd, qL, kL, kb, 4);
    defer fx.deinit();
    const scale: f32 = 1.0 / 16.0;

    const ref = try attn256Reference(q, k, v, scale, "array", fx.mask, s);
    defer _ = mlx.mlx_array_free(ref);
    for ([_]c_int{ 16, 32 }) |bk| {
        qsa_gather_bk_override = bk;
        const out = (try gatherQsa256(s, q, k, v, scale, fx.blocks, 4)) orelse return error.GatherDeclined;
        defer _ = mlx.mlx_array_free(out);
        try std.testing.expect(!qsa_gather_used_nax);
        try std.testing.expect(try attn256MaxDiff(out, ref, s) < 0.005);
    }

    // The production expansion (fallback arm + fixture trace) is the same mask.
    const expanded = try qsaMaskFromBlocks(s, fx.blocks, kL, 4);
    defer _ = mlx.mlx_array_free(expanded);
    var ours32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ours32);
    try mlx.check(mlx.mlx_astype(&ours32, expanded, .float32, s));
    var ref32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ref32);
    try mlx.check(mlx.mlx_astype(&ref32, fx.mask, .float32, s));
    try std.testing.expectEqual(@as(f32, 0), try attn256MaxDiff(ours32, ref32, s));

    // Kill switch declines; so does a non-int32 selection.
    transformer.qsa_gather_override = false;
    try std.testing.expect((try gatherQsa256(s, q, k, v, scale, fx.blocks, 4)) == null);
    transformer.qsa_gather_override = true;
    try std.testing.expect((try gatherQsa256(s, q, k, v, scale, ours32, 4)) == null);
}

test "gatherQsa256: lazy transposed q and strided blocks match contiguous reference" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    transformer.qsa_gather_override = true;
    defer transformer.qsa_gather_override = null;
    qsa_nax_override = false;
    defer qsa_nax_override = null;
    var prng = std.Random.DefaultPrng.init(0x9a7e_1403);
    const rnd = prng.random();

    const qL: c_int = 20;
    const kL: c_int = 64;
    const kb: c_int = 8;
    const q_src = try attn256RandBf16(rnd, &[_]c_int{ 1, 24, 256, qL }, s);
    defer _ = mlx.mlx_array_free(q_src);
    var q_lazy = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_lazy);
    try mlx.check(mlx.mlx_transpose_axes(&q_lazy, q_src, &[_]c_int{ 0, 1, 3, 2 }, 4, s));

    const k = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, kL, 256 }, s);
    defer _ = mlx.mlx_array_free(k);
    const v = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, kL, 256 }, s);
    defer _ = mlx.mlx_array_free(v);

    var fx = try QsaBlockFixture.build(rnd, qL, kL, kb, 4);
    defer fx.deinit();
    var zeros = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(zeros);
    try mlx.check(mlx.mlx_zeros(&zeros, &[_]c_int{ 1, qL, kb }, 3, .int32, s));
    var b_double = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b_double);
    const pair = [_]mlx.mlx_array{ fx.blocks, zeros };
    const pv = mlx.mlx_vector_array_new_data(&pair, 2);
    defer _ = mlx.mlx_vector_array_free(pv);
    try mlx.check(mlx.mlx_stack_axis(&b_double, pv, 3, s));
    var b_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b_flat);
    try mlx.check(mlx.mlx_reshape(&b_flat, b_double, &[_]c_int{ 1, qL, kb * 2 }, 3, s));
    var b_lazy = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b_lazy);
    try mlx.check(mlx.mlx_slice(&b_lazy, b_flat, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, qL, kb * 2 }, 3, &[_]c_int{ 1, 1, 2 }, 3, s));

    const scale: f32 = 1.0 / 16.0;
    const got = (try gatherQsa256(s, q_lazy, k, v, scale, b_lazy, 4)) orelse return error.GatherDeclined;
    defer _ = mlx.mlx_array_free(got);
    var q_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_c);
    try mlx.check(mlx.mlx_contiguous(&q_c, q_lazy, false, s));
    const want = (try gatherQsa256(s, q_c, k, v, scale, fx.blocks, 4)) orelse return error.GatherDeclined;
    defer _ = mlx.mlx_array_free(want);
    try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(got, want, s));
}

test "gatherQsa256 NAX: qsa_nax_range long two-segment prefill keeps selected prefix values" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !verifyQmmNaxAvailable() or !qsaNaxOsOk()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const rows = 1197;
    const topk = 512;
    const picks = try std.testing.allocator.alloc(i32, rows * topk);
    defer std.testing.allocator.free(picks);
    for (picks, 0..) |*b, i| b.* = @intCast(i % topk);
    const blocks = mlx.mlx_array_new_data(picks.ptr, &[_]c_int{ 1, rows, topk }, 3, .int32);
    defer _ = mlx.mlx_array_free(blocks);

    var q = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q);
    var prefix = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(prefix);
    var tail = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tail);
    try mlx.check(mlx.mlx_ones(&q, &[_]c_int{ 1, 16, rows, 256 }, 4, .bfloat16, s));
    try mlx.check(mlx.mlx_ones(&prefix, &[_]c_int{ 1, 2, 4634, 256 }, 4, .bfloat16, s));
    try mlx.check(mlx.mlx_zeros(&tail, &[_]c_int{ 1, 2, 34288, 256 }, 4, .bfloat16, s));

    // Every selected block is in the all-one prefix. Only the partial causal block can see zeros.
    qsa_nax_range_logged[1] = false;
    const got = (try gatherQsa256TwoSeg(s, q, prefix, prefix, tail, tail, 1.0 / 16.0, blocks, 4)) orelse return error.GatherDeclined;
    defer _ = mlx.mlx_array_free(got);
    try std.testing.expect(qsa_gather_used_nax and qsa_gather_used_pair);
    try std.testing.expectEqual(@as(f32, 0), try attn256MaxDiff(got, q, s));
    try std.testing.expect(qsa_nax_range_logged[1]);
}

test "gatherQsa256 NAX: qsa_nax_range at the KV threshold is bit-identical across a split inside a block" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !verifyQmmNaxAvailable() or !qsaNaxOsOk()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var g = @import("../../../mlx/ops.zig").Graph.init(std.testing.allocator, s);
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(0x2e61);
    const rnd = prng.random();
    const rows = QSA_NAX_RANGE_MIN_Q + 1;
    const len = QSA_NAX_RANGE_MIN_KV;
    const q = try g.adopt(try attn256RandBf16(rnd, &.{ 1, 16, rows, 256 }, s));
    const k = try g.adopt(try attn256RandBf16(rnd, &.{ 1, 2, len, 256 }, s));
    const v = try g.adopt(try attn256RandBf16(rnd, &.{ 1, 2, len, 256 }, s));
    var fx = try QsaBlockFixture.build(rnd, rows, len, 512, 4);
    defer fx.deinit();
    const want = (try gatherQsa256(s, q, k, v, 1.0 / 16.0, fx.blocks, 4)) orelse return error.GatherDeclined;
    defer _ = mlx.mlx_array_free(want);
    for ([_]c_int{ 4634, len - rows }) |cut| {
        const pk = try g.sliceAxis(k, 2, 0, cut);
        const pv = try g.sliceAxis(v, 2, 0, cut);
        const tk = try g.sliceAxis(k, 2, cut, len);
        const tv = try g.sliceAxis(v, 2, cut, len);
        qsa_nax_range_logged[1] = false;
        const got = (try gatherQsa256TwoSeg(s, q, pk, pv, tk, tv, 1.0 / 16.0, fx.blocks, 4)) orelse return error.GatherDeclined;
        defer _ = mlx.mlx_array_free(got);
        try std.testing.expect(qsa_nax_range_logged[1]);
        try std.testing.expect(try @import("../../../sdk/testing/parity.zig").bf16BitEqual(got, want, s));
    }
}

test "qsaPackedGatherServesView: routes gqa=8 vs gqa=12 and enforces sym_i8 gs=16" {
    const dummy = mlx.mlx_array{ .ctx = @ptrFromInt(8) };
    const sym8_view = DenseKVView{
        .k = .{ .ctx = null },
        .v = .{ .ctx = null },
        .owned = false,
        .scheme = .sym_i8,
        .k_triple_q = dummy,
        .k_triple_scales = dummy,
        .v_triple_q = dummy,
        .v_triple_scales = dummy,
        .bits = 8,
        .group_size = 16,
    };
    const bad_gs = DenseKVView{
        .k = .{ .ctx = null },
        .v = .{ .ctx = null },
        .owned = false,
        .scheme = .sym_i8,
        .k_triple_q = dummy,
        .k_triple_scales = dummy,
        .v_triple_q = dummy,
        .v_triple_scales = dummy,
        .bits = 8,
        .group_size = 64,
    };
    const dense_view = DenseKVView{ .k = dummy, .v = dummy, .owned = false };

    try std.testing.expect(!qsaPackedGatherServesView(&dense_view, 8, 256, 70_000, 512, 4));
    try std.testing.expect(!qsaPackedGatherServesView(&bad_gs, 8, 256, 70_000, 512, 4));
    // Past 64k KV: direct packed gather serves regardless of GQA.
    try std.testing.expect(qsaPackedGatherServesView(&sym8_view, 8, 2048, 70_000, 512, 4));
    // Below 64k KV with high reuse: gqa=8 stays on dequant+paired NAX; low reuse takes packed gather.
    try std.testing.expect(!qsaPackedGatherServesView(&sym8_view, 8, 2048, 8192, 512, 4));
    try std.testing.expect(qsaPackedGatherServesView(&sym8_view, 8, 16, 16384, 512, 4));
}

test "gatherQsa256SymI8: NAX and non-NAX match F32 reference at Hq=16 (Qwen4-35B) and Hq=24, including QSAFE and probe latch" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const prev_nax = qsa_nax_override;
    const prev_flip = qsa_nax_probe_flip_sym_i8_override;
    const prev_probe = qsa_nax_probe_shared.get().load(.monotonic);
    defer {
        qsa_nax_override = prev_nax;
        qsa_nax_probe_flip_sym_i8_override = prev_flip;
        qsa_nax_probe_shared.get().store(prev_probe, .monotonic);
    }

    var prng = std.Random.DefaultPrng.init(0x5A8_35B0);
    const rnd = prng.random();
    const ratio: c_int = 4;
    const kb: c_int = 32;
    const kv: c_int = 320;
    const seq_len: c_int = 16;
    const scale: f32 = 1.0 / 16.0;

    for ([_]c_int{ 16, 24 }) |hq| {
        const q = try attn256RandBf16(rnd, &[_]c_int{ 1, hq, seq_len, 256 }, s);
        defer _ = mlx.mlx_array_free(q);
        const k_dense = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, kv, 256 }, s);
        defer _ = mlx.mlx_array_free(k_dense);
        const v_dense = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, kv, 256 }, s);
        defer _ = mlx.mlx_array_free(v_dense);
        var kq = try kv_quant.quantizeSymI8(s, k_dense, 16);
        defer kq.deinit();
        var vq = try kv_quant.quantizeSymI8(s, v_dense, 16);
        defer vq.deinit();
        const k_dq = try kv_quant.dequantizeSymI8(s, kq.q, kq.scales, 16, .bfloat16);
        defer _ = mlx.mlx_array_free(k_dq);
        const v_dq = try kv_quant.dequantizeSymI8(s, vq.q, vq.scales, 16, .bfloat16);
        defer _ = mlx.mlx_array_free(v_dq);

        var fx = try QsaBlockFixture.build(rnd, seq_len, kv, kb, ratio);
        defer fx.deinit();
        const mask = try qsaMaskFromBlocks(s, fx.blocks, kv, ratio);
        defer _ = mlx.mlx_array_free(mask);
        const ref = try attn256Reference(q, k_dq, v_dq, scale, "array", mask, s);
        defer _ = mlx.mlx_array_free(ref);

        const view = DenseKVView{
            .k = .{ .ctx = null },
            .v = .{ .ctx = null },
            .owned = false,
            .scheme = .sym_i8,
            .k_triple_q = kq.q,
            .k_triple_scales = kq.scales,
            .v_triple_q = vq.q,
            .v_triple_scales = vq.scales,
            .bits = 8,
            .group_size = 16,
            .kv_cap = kv,
        };

        // Non-NAX sym8 gather.
        qsa_nax_override = false;
        const stock_out = (try gatherQsa256SymI8(s, q, &view, scale, fx.blocks, ratio)) orelse return error.GatherDeclined;
        defer _ = mlx.mlx_array_free(stock_out);
        try std.testing.expect(!qsa_gather_used_nax);
        try std.testing.expect((try attn256MaxDiff(stock_out, ref, s)) < 0.02);

        // NAX sym8 gather (when hardware supports M5+ NAX).
        if (verifyQmmNaxAvailable() and qsaNaxOsOk()) {
            qsa_nax_override = true;
            const nax_out = (try gatherQsa256SymI8(s, q, &view, scale, fx.blocks, ratio)) orelse return error.GatherDeclined;
            defer _ = mlx.mlx_array_free(nax_out);
            try std.testing.expect(qsa_gather_used_nax);
            try std.testing.expect((try attn256MaxDiff(nax_out, ref, s)) < 0.02);
            try std.testing.expect((try attn256MaxDiff(nax_out, stock_out, s)) < 0.02);
        }
    }

    // Independent sym_i8 probe latch must disable NAX sym_i8 without disturbing dense NAX.
    if (verifyQmmNaxAvailable() and qsaNaxOsOk()) {
        qsa_nax_override = null;
        qsa_nax_probe_shared.get().store(0, .monotonic);
        qsa_nax_probe_flip_sym_i8_override = true;
        qsaNaxArm();
        try std.testing.expect(qsaNaxEnabled());
        try std.testing.expect(qsaNaxSymI8ProbeFailed());
        try std.testing.expect(!qsaNaxSymI8Enabled());
    }
}
