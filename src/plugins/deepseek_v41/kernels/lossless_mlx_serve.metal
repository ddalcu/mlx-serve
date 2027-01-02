// Native DeepSeek-V4.1 BF16, MXFP4 and MXFP8 kernels.
// From botdevhq/mlx-serve (MIT); see NOTICE.

// @section common
inline uint lossless_f32_key(float v) {
    uint u = as_type<uint>(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// @section mpp_hdr
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

// @section lossless_woa_bf16
// Grouped BF16 wo_a on Metal 4 NAX (execution_simdgroups<8>, 128x128 dynamic_extent) with
// order1 grid swizzle (interleaving groups along X) and fused [G, M, N] -> [M, G*N] store.
// Grid: (G * (N / 128) * 256, ceil(M / 128), 1), TG: (256, 1, 1).
// Inputs: x [G, M, K] bf16, w [G, N, K] bf16, meta [4] u32 = {M, N, G, K}.
// Output: y [M, G*N] bf16.
const uint M = meta[0];
const uint N_ = meta[1];
const uint G_ = meta[2];
const uint K_ = meta[3];
const uint n_tiles = N_ / 128u;
const uint tg_x = threadgroup_position_in_grid.x;
const uint g = tg_x / n_tiles;
const uint nt = tg_x % n_tiles;
const uint m0 = threadgroup_position_in_grid.y * 128u;
const uint n0 = nt * 128u;
if (g >= G_ || m0 >= M) return;

const int rem_m = int(min(128u, M - m0));
tensor<device bfloat, dextents<int, 2>, tensor_inline> A(
    (device bfloat*)(x + size_t(g) * size_t(M) * size_t(K_)),
    dextents<int, 2>(int(K_), int(M)));
tensor<device bfloat, dextents<int, 2>, tensor_inline> B(
    (device bfloat*)(w + size_t(g) * size_t(N_) * size_t(K_)),
    dextents<int, 2>(int(K_), int(N_)));
tensor<device bfloat, dextents<int, 2>, tensor_inline> C(
    (device bfloat*)y,
    dextents<int, 2>(int(G_ * N_), int(M)));

constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    128, 128, dynamic_extent, false, true, false,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<8>> op;

if (rem_m == 128) {
    auto sA = A.template slice<dynamic_extent, 128>(0, int(m0));
    auto sB = B.template slice<dynamic_extent, 128>(0, int(n0));
    auto sC = C.template slice<128, 128>(int(g * N_ + n0), int(m0));
    op.run(sA, sB, sC);
} else {
    auto sA = A.template slice<dynamic_extent, dynamic_extent>(0, int(m0));
    auto sB = B.template slice<dynamic_extent, 128>(0, int(n0));
    auto sC = C.template slice<128, dynamic_extent>(int(g * N_ + n0), int(m0));
    op.run(sA, sB, sC);
}

// @section lossless_woa_bf16_mgk
// Zero-concat grouped BF16 wo_a on Metal 4 NAX (execution_simdgroups<8>, 128x128) reading
// direct [M, G, K] heads region (written by sat pv_heads) and storing [M, G*N] bf16.
// Grid: (G * (N / 128) * 256, ceil(M / 128), 1), TG: (256, 1, 1). Template: K_DIM.
// Inputs: x [M, G, K] bf16, w [G, N, K] bf16, meta [4] u32 = {M, N, G, K}.
// Output: y [M, G*N] bf16.
const uint M = meta[0];
const uint N_ = meta[1];
const uint G_ = meta[2];
const uint K_ = meta[3];
const uint n_tiles = N_ / 128u;
const uint tg_x = threadgroup_position_in_grid.x;
const uint g = tg_x / n_tiles;
const uint nt = tg_x % n_tiles;
const uint m0 = threadgroup_position_in_grid.y * 128u;
const uint n0 = nt * 128u;
if (g >= G_ || m0 >= M) return;

const int rem_m = int(min(128u, M - m0));
tensor<device bfloat, dextents<int, 2>, tensor_inline> A(
    (device bfloat*)x,
    dextents<int, 2>(int(G_ * K_), int(M)));
tensor<device bfloat, dextents<int, 2>, tensor_inline> B(
    (device bfloat*)(w + size_t(g) * size_t(N_) * size_t(K_)),
    dextents<int, 2>(int(K_), int(N_)));
tensor<device bfloat, dextents<int, 2>, tensor_inline> C(
    (device bfloat*)y,
    dextents<int, 2>(int(G_ * N_), int(M)));

constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    128, 128, dynamic_extent, false, true, false,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<8>> op;

if (rem_m == 128) {
    auto sA = A.template slice<K_DIM, 128>(int(g * K_), int(m0));
    auto sB = B.template slice<dynamic_extent, 128>(0, int(n0));
    auto sC = C.template slice<128, 128>(int(g * N_ + n0), int(m0));
    op.run(sA, sB, sC);
} else {
    auto sA = A.template slice<K_DIM, dynamic_extent>(int(g * K_), int(m0));
    auto sB = B.template slice<dynamic_extent, 128>(0, int(n0));
    auto sC = C.template slice<128, dynamic_extent>(int(g * N_ + n0), int(m0));
    op.run(sA, sB, sC);
}

// @section lossless_lin_bf16_sg8
// Exact BF16 dense linear y = x @ w^T on Metal 4 NAX (execution_simdgroups<8>, 128x128).
// Grid: (ceil(N / 128) * 256, ceil(M / 128), 1), TG: (256, 1, 1).
// Inputs: x [M, K] bf16, w [N, K] bf16, meta [3] u32 = {M, N, K}.
// Output: y [M, N] bf16.
const uint M = meta[0];
const uint N_ = meta[1];
const uint K_ = meta[2];
const uint n0 = threadgroup_position_in_grid.x * 128u;
const uint m0 = threadgroup_position_in_grid.y * 128u;
if (m0 >= M || n0 >= N_) return;

const int rem_m = int(min(128u, M - m0));
const int rem_n = int(min(128u, N_ - n0));
tensor<device bfloat, dextents<int, 2>, tensor_inline> A(
    (device bfloat*)x, dextents<int, 2>(int(K_), int(M)));
tensor<device bfloat, dextents<int, 2>, tensor_inline> B(
    (device bfloat*)w, dextents<int, 2>(int(K_), int(N_)));
tensor<device bfloat, dextents<int, 2>, tensor_inline> C(
    (device bfloat*)y, dextents<int, 2>(int(N_), int(M)));

constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    128, 128, dynamic_extent, false, true, false,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<8>> op;

if (rem_m == 128 && rem_n == 128) {
    auto sA = A.template slice<dynamic_extent, 128>(0, int(m0));
    auto sB = B.template slice<dynamic_extent, 128>(0, int(n0));
    auto sC = C.template slice<128, 128>(int(n0), int(m0));
    op.run(sA, sB, sC);
} else {
    auto sA = A.template slice<dynamic_extent, dynamic_extent>(0, int(m0));
    auto sB = B.template slice<dynamic_extent, dynamic_extent>(0, int(n0));
    auto sC = C.template slice<dynamic_extent, dynamic_extent>(int(n0), int(m0));
    op.run(sA, sB, sC);
}

// @section lossless_topk
// Bit-exact 2-pass 10-bit 4-banked radix + threadgroup bitonic top-k selection.
// Identical IEEE-754 order, lower-index tie-breaking, and ascending output index order as topk.metal.
// Exact multi-pass fallback when threshold 10-bit bucket exceeds MAX_EQ (2048) or K > 512.
const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const int l = int(threadgroup_position_in_grid.y);
const int n = x_shape[1];
const auto xr = x + size_t(l) * size_t(n);
constexpr uint NBINS = 1024u;
constexpr uint NBANKS = 4u;
constexpr uint MAX_EQ = 2048u;
threadgroup atomic_uint sh_a[NBANKS * NBINS];
threadgroup atomic_uint hist2[256];
threadgroup uint t_sel[3];
threadgroup uint t_part[TG / 32];
threadgroup atomic_uint cnt_gt, cnt_eq;
threadgroup uint tg_gt[512];

const uint bank_off = (sg & (NBANKS - 1u)) * NBINS;
for (uint i = tid; i < NBANKS * NBINS; i += TG) {
    atomic_store_explicit(&sh_a[i], 0u, metal::memory_order_relaxed);
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);

if ((n & 3) == 0) {
    const device float4* xr4 = (const device float4*)xr;
    const int n4 = n >> 2;
    for (int i4 = int(tid); i4 < n4; i4 += TG) {
        const float4 v = xr4[i4];
        atomic_fetch_add_explicit(&sh_a[bank_off + (lossless_f32_key(v.x) >> 22)], 1u, metal::memory_order_relaxed);
        atomic_fetch_add_explicit(&sh_a[bank_off + (lossless_f32_key(v.y) >> 22)], 1u, metal::memory_order_relaxed);
        atomic_fetch_add_explicit(&sh_a[bank_off + (lossless_f32_key(v.z) >> 22)], 1u, metal::memory_order_relaxed);
        atomic_fetch_add_explicit(&sh_a[bank_off + (lossless_f32_key(v.w) >> 22)], 1u, metal::memory_order_relaxed);
    }
} else {
    for (int i = int(tid); i < n; i += TG) {
        atomic_fetch_add_explicit(&sh_a[bank_off + (lossless_f32_key(xr[i]) >> 22)], 1u, metal::memory_order_relaxed);
    }
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);

constexpr uint B_PER_T = NBINS / TG;
uint my_c[B_PER_T];
uint my_sum = 0u;
#pragma unroll
for (uint j = 0u; j < B_PER_T; ++j) {
    const uint b = (NBINS - 1u) - (tid * B_PER_T + j);
    uint c = 0u;
    #pragma unroll
    for (uint bk = 0u; bk < NBANKS; ++bk) {
        c += atomic_load_explicit(&sh_a[bk * NBINS + b], metal::memory_order_relaxed);
    }
    my_c[j] = c;
    my_sum += c;
}
const uint sg_ex = metal::simd_prefix_exclusive_sum(my_sum);
if (lane == 31u) t_part[sg] = sg_ex + my_sum;
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
uint sg_off = 0u;
for (uint g = 0u; g < sg; ++g) sg_off += t_part[g];
const uint before = sg_off + sg_ex;
if (before < uint(K) && before + my_sum >= uint(K)) {
    uint acc = before;
    for (uint j = 0u; j < B_PER_T; ++j) {
        if (acc + my_c[j] >= uint(K)) {
            t_sel[0] = (NBINS - 1u) - (tid * B_PER_T + j);
            t_sel[1] = uint(K) - acc;
            t_sel[2] = my_c[j];
            break;
        }
        acc += my_c[j];
    }
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
const uint bin10 = t_sel[0];
uint krem = t_sel[1];
const uint c_bin = t_sel[2];

threadgroup uint* tg_eq_idx = (threadgroup uint*)sh_a;
threadgroup uint* tg_eq_key = tg_eq_idx + MAX_EQ;

if (c_bin <= MAX_EQ && uint(K) <= 512u) {
    if (tid == 0u) {
        atomic_store_explicit(&cnt_gt, 0u, metal::memory_order_relaxed);
        atomic_store_explicit(&cnt_eq, 0u, metal::memory_order_relaxed);
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if ((n & 3) == 0) {
        const device float4* xr4 = (const device float4*)xr;
        const int n4 = n >> 2;
        for (int i4 = int(tid); i4 < n4; i4 += TG) {
            const float4 v = xr4[i4];
            const int base_i = i4 << 2;
            const uint ks[4] = {
                lossless_f32_key(v.x), lossless_f32_key(v.y),
                lossless_f32_key(v.z), lossless_f32_key(v.w)
            };
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint b = ks[c] >> 22;
                if (b > bin10) {
                    tg_gt[atomic_fetch_add_explicit(&cnt_gt, 1u, metal::memory_order_relaxed)] = uint(base_i + c);
                } else if (b == bin10) {
                    const uint p = atomic_fetch_add_explicit(&cnt_eq, 1u, metal::memory_order_relaxed);
                    tg_eq_idx[p] = uint(base_i + c);
                    tg_eq_key[p] = ks[c];
                }
            }
        }
    } else {
        for (int i = int(tid); i < n; i += TG) {
            const uint k = lossless_f32_key(xr[i]);
            const uint b = k >> 22;
            if (b > bin10) {
                tg_gt[atomic_fetch_add_explicit(&cnt_gt, 1u, metal::memory_order_relaxed)] = uint(i);
            } else if (b == bin10) {
                const uint p = atomic_fetch_add_explicit(&cnt_eq, 1u, metal::memory_order_relaxed);
                tg_eq_idx[p] = uint(i);
                tg_eq_key[p] = k;
            }
        }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    const uint n_eq = atomic_load_explicit(&cnt_eq, metal::memory_order_relaxed);

    uint prefix = bin10 << 22;
    uint rem = krem;
    const int shifts[3] = {14, 7, 0};
    const uint masks[3] = {255u, 127u, 127u};
    const uint hmasks[3] = {0xFFC00000u, 0xFFFFC000u, 0xFFFFFF80u};
    for (int pass = 0; pass < 3; ++pass) {
        const int sh = shifts[pass];
        const uint nb_p = masks[pass] + 1u;
        const uint hm = hmasks[pass];
        if (tid < nb_p) atomic_store_explicit(&hist2[tid], 0u, metal::memory_order_relaxed);
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        for (uint i = tid; i < n_eq; i += TG) {
            const uint k = tg_eq_key[i];
            if ((k & hm) == prefix) atomic_fetch_add_explicit(&hist2[(k >> sh) & masks[pass]], 1u, metal::memory_order_relaxed);
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const uint per = nb_p >> 5;
            uint c[8], tot = 0u;
            for (uint j = 0u; j < per; ++j) {
                c[j] = atomic_load_explicit(&hist2[(nb_p - 1u) - (lane * per + j)], metal::memory_order_relaxed);
                tot += c[j];
            }
            const uint bef = metal::simd_prefix_exclusive_sum(tot);
            if (bef < rem && bef + tot >= rem) {
                uint acc = bef;
                uint j = 0u;
                for (; j < per; ++j) { if (acc + c[j] >= rem) break; acc += c[j]; }
                t_sel[0] = prefix | (((nb_p - 1u) - (lane * per + j)) << sh);
                t_sel[1] = rem - acc;
            }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        prefix = t_sel[0];
        rem = t_sel[1];
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }

    if (tid == 0u) atomic_store_explicit(&cnt_eq, 0u, metal::memory_order_relaxed);
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    for (uint i = tid; i < n_eq; i += TG) {
        const uint k = tg_eq_key[i];
        if (k > prefix) {
            tg_gt[atomic_fetch_add_explicit(&cnt_gt, 1u, metal::memory_order_relaxed)] = tg_eq_idx[i];
            tg_eq_key[i] = 0xFFFFFFFFu;
        } else if (k == prefix) {
            atomic_fetch_add_explicit(&cnt_eq, 1u, metal::memory_order_relaxed);
            tg_eq_key[i] = tg_eq_idx[i];
        } else {
            tg_eq_key[i] = 0xFFFFFFFFu;
        }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    const uint n_ties = atomic_load_explicit(&cnt_eq, metal::memory_order_relaxed);
    const uint cur_gt = atomic_load_explicit(&cnt_gt, metal::memory_order_relaxed);
    // Ensure every SIMD group reads cnt_eq before thread 0 resets it below.
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    const uint need_ties = uint(K) - cur_gt;
    if (n_ties <= need_ties) {
        if (tid == 0u) atomic_store_explicit(&cnt_eq, 0u, metal::memory_order_relaxed);
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        for (uint i = tid; i < n_eq; i += TG) {
            const uint idx_v = tg_eq_key[i];
            if (idx_v != 0xFFFFFFFFu) {
                tg_gt[cur_gt + atomic_fetch_add_explicit(&cnt_eq, 1u, metal::memory_order_relaxed)] = idx_v;
            }
        }
    } else {
        if (tid == 0u) atomic_store_explicit(&cnt_eq, 0u, metal::memory_order_relaxed);
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        for (uint i = tid; i < n_eq; i += TG) {
            const uint idx_v = tg_eq_key[i];
            if (idx_v != 0xFFFFFFFFu) {
                tg_eq_idx[atomic_fetch_add_explicit(&cnt_eq, 1u, metal::memory_order_relaxed)] = idx_v;
            }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        uint p2 = 1u;
        while (p2 < n_ties) p2 <<= 1;
        for (uint i = n_ties + tid; i < p2; i += TG) tg_eq_idx[i] = 0xFFFFFFFFu;
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        for (uint size = 2u; size <= p2; size <<= 1) {
            for (uint stride = size >> 1; stride > 0u; stride >>= 1) {
                for (uint i = tid; i < (p2 >> 1); i += TG) {
                    const uint pos = 2u * i - (i & (stride - 1u));
                    const bool asc = ((pos & size) == 0u);
                    const uint a = tg_eq_idx[pos], b = tg_eq_idx[pos + stride];
                    if ((a > b) == asc) { tg_eq_idx[pos] = b; tg_eq_idx[pos + stride] = a; }
                }
                threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            }
        }
        for (uint i = tid; i < need_ties; i += TG) tg_gt[cur_gt + i] = tg_eq_idx[i];
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    uint p2k = 1u;
    while (p2k < uint(K)) p2k <<= 1;
    for (uint i = uint(K) + tid; i < p2k; i += TG) tg_gt[i] = 0xFFFFFFFFu;
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    for (uint size = 2u; size <= p2k; size <<= 1) {
        for (uint stride = size >> 1; stride > 0u; stride >>= 1) {
            for (uint i = tid; i < (p2k >> 1); i += TG) {
                const uint pos = 2u * i - (i & (stride - 1u));
                const bool asc = ((pos & size) == 0u);
                const uint a = tg_gt[pos], b = tg_gt[pos + stride];
                if ((a > b) == asc) { tg_gt[pos] = b; tg_gt[pos + stride] = a; }
            }
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
    }
    for (uint i = tid; i < uint(K); i += TG) out[size_t(l) * uint(K) + i] = int(tg_gt[i]);
    return;
}

// Exact fallback for huge tie-bins (c_bin > 2048 or K > 512): remaining 8 + 7 + 7 radix passes.
uint prefix = bin10 << 22;
const int shifts[3] = {14, 7, 0};
const uint masks[3] = {255u, 127u, 127u};
const uint hmasks[3] = {0xFFC00000u, 0xFFFFC000u, 0xFFFFFF80u};
for (int pass = 0; pass < 3; ++pass) {
    const int sh = shifts[pass];
    const uint nb_p = masks[pass] + 1u;
    const uint hm = hmasks[pass];
    if (tid < nb_p) atomic_store_explicit(&hist2[tid], 0u, metal::memory_order_relaxed);
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    for (int i = int(tid); i < n; i += TG) {
        const uint key = lossless_f32_key(xr[i]);
        if ((key & hm) == prefix) atomic_fetch_add_explicit(&hist2[(key >> sh) & masks[pass]], 1u, metal::memory_order_relaxed);
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint per = nb_p >> 5;
        uint c[8], tot = 0u;
        for (uint j = 0u; j < per; ++j) {
            c[j] = atomic_load_explicit(&hist2[(nb_p - 1u) - (lane * per + j)], metal::memory_order_relaxed);
            tot += c[j];
        }
        const uint bef = metal::simd_prefix_exclusive_sum(tot);
        if (bef < krem && bef + tot >= krem) {
            uint acc = bef;
            uint j = 0u;
            for (; j < per; ++j) { if (acc + c[j] >= krem) break; acc += c[j]; }
            t_sel[0] = prefix | (((nb_p - 1u) - (lane * per + j)) << sh);
            t_sel[1] = krem - acc;
        }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    prefix = t_sel[0];
    krem = t_sel[1];
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
}
const int C = (n + TG - 1) / TG;
const int i0 = int(tid) * C;
const int i1 = metal::min(n, i0 + C);
uint gt = 0u, eq = 0u;
for (int i = i0; i < i1; ++i) {
    const uint key = lossless_f32_key(xr[i]);
    gt += key > prefix;
    eq += key == prefix;
}
uint s = metal::simd_prefix_exclusive_sum(eq);
if (lane == 31u) t_part[sg] = s + eq;
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
uint off = 0u;
for (uint g = 0u; g < sg; ++g) off += t_part[g];
const uint eq_before = s + off;
const uint take = eq_before >= krem ? 0u : metal::min(eq, krem - eq_before);
const uint sel = gt + take;
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
s = metal::simd_prefix_exclusive_sum(sel);
if (lane == 31u) t_part[sg] = s + sel;
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
off = 0u;
for (uint g = 0u; g < sg; ++g) off += t_part[g];
uint pos = s + off, taken = 0u;
for (int i = i0; i < i1; ++i) {
    const uint key = lossless_f32_key(xr[i]);
    if (key > prefix || (key == prefix && taken < take)) {
        taken += key == prefix;
        out[size_t(l) * uint(K) + pos++] = i;
    }
}

// @section lossless_wide_reduce_1_hc
// Fused vectorized (vec4) MoE routed combine + shared add + HC expand.
// Grid: (D / 4, rows, 1), TG: (128, 1, 1).
// Templates: D, TOPK, HC, T.
const uint col4 = thread_position_in_grid.x;
const uint row_i = thread_position_in_grid.y;
constexpr uint D4 = uint(D) / 4u;
const size_t base = size_t(row_i) * uint(TOPK);
const device vec<T, 4>* p0v = (const device vec<T, 4>*)p0;
const device vec<T, 4>* shv = (const device vec<T, 4>*)sh;
const device vec<T, 4>* rsv = (const device vec<T, 4>*)res;
device vec<T, 4>* yv_out = (device vec<T, 4>*)y;
float4 s = float4(0.0f);
#pragma unroll
for (uint j = 0u; j < uint(TOPK); ++j) {
    s += float4(p0v[size_t(inv[base + j]) * D4 + col4]);
}
s += float4(shv[size_t(row_i) * D4 + col4]);
const float4 y_f = float4(vec<T, 4>(T(s.x), T(s.y), T(s.z), T(s.w)));
float4 sv[HC];
#pragma unroll
for (uint j = 0u; j < uint(HC); ++j) {
    sv[j] = float4(rsv[(size_t(row_i) * uint(HC) + j) * D4 + col4]);
}
#pragma unroll
for (uint h = 0u; h < uint(HC); ++h) {
    float4 acc_hc = float4(0.0f);
    #pragma unroll
    for (uint j = 0u; j < uint(HC); ++j) {
        acc_hc = metal::fma(comb[(size_t(row_i) * uint(HC) + j) * uint(HC) + h], sv[j], acc_hc);
    }
    const float4 o = metal::fma(post[size_t(row_i) * uint(HC) + h], y_f, acc_hc);
    yv_out[(size_t(row_i) * uint(HC) + h) * D4 + col4] = vec<T, 4>(T(o.x), T(o.y), T(o.z), T(o.w));
}

// @section lossless_moe_sort
// Single-TG stable GPU counting sort for decode MoE batches (n = R * TOPK <= 512, E <= 384).
// Replaces 2x argsort + floor_divide + 2x take (5 launches -> 1 launch).
// Inputs: idx [n] u32, wts [n] f32.
// Outputs: rows [n] u32, sidx [n] u32, inv [n] u32, ws [n] f32.
// Grid: (256, 1, 1), TG: (256, 1, 1). Templates: E_MAX, TOPK.
const uint tid = thread_index_in_threadgroup;
const uint n = uint(idx_shape[0]);
threadgroup uint cnt[E_MAX];
threadgroup uint pos[E_MAX];
for (uint e = tid; e < uint(E_MAX); e += 256u) cnt[e] = 0u;
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
if (tid == 0u) {
    for (uint i = 0u; i < n; ++i) {
        const uint raw = idx[i];
        const uint e = (raw < uint(E_MAX)) ? raw : 0u;
        cnt[e]++;
    }
    uint acc = 0u;
    for (uint e = 0u; e < uint(E_MAX); ++e) {
        pos[e] = acc;
        acc += cnt[e];
    }
    for (uint i = 0u; i < n; ++i) {
        const uint raw = idx[i];
        const uint e = (raw < uint(E_MAX)) ? raw : 0u;
        const uint dst = pos[e]++;
        rows[dst] = i / uint(TOPK);
        sidx[dst] = e;
        inv[i] = dst;
        ws[dst] = wts[i];
    }
}

// @section end
