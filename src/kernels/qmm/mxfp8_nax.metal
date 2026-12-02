// MXFP8 matmul2d(16, 32, 32) NAX kernel for 9..32 rows on M5+ GPUs (Metal 4.1+).
// Uses 16x32x32 tiles (Metal 4.1 matmul2d(8, 32, 32) on FP8 returns zeros on M5).
// Reads M, N, K from x_shape / w_q_shape so one pipeline serves all projection shapes.
const int K = x_shape[x_ndim - 1];
int M = 1;
for (int i = 0; i < x_ndim - 1; ++i) M *= x_shape[i];
const int N = w_q_shape[0];
const int KG = K / 32;

const int m0 = int(threadgroup_position_in_grid.y) * BM;
const int n0 = int(threadgroup_position_in_grid.x) * 32;
if (m0 >= M || n0 >= N) return;
const int rows = min(BM, M - m0);
const int cols = min(32, N - n0);
const uint sg_id = simdgroup_index_in_threadgroup;

#ifdef MXFP8_NAX_NATIVE
#ifndef __HAVE_METAL_FP8_E4M3_FORMAT_TYPE__
#error "MXFP8_NAX_NATIVE requires Metal 4.1 __HAVE_METAL_FP8_E4M3_FORMAT_TYPE__"
#endif
// Native FP8 path (T = half on Metal 4.1): register e8m0 scale FMA avoids tensor_blockwise indirection.
threadgroup float partial[(NSG > 1 ? NSG - 1 : 1)][16 * 32];

tensor<device half, dextents<int, 2>, tensor_inline> A(
    (device half*)x + (size_t)m0 * K,
    dextents<int, 2>(K, rows),
    array<int, 2>{1, K});
tensor<device metal_fp8_e4m3_format, dextents<int, 2>, tensor_inline> B(
    (device uchar*)w_q + (size_t)n0 * K,
    dextents<int, 2>(K, cols),
    array<int, 2>{1, K});

constexpr auto desc = matmul2d_descriptor(
    16, 32, 32, false, true, false,
    matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroup> op;

auto a0 = A.template slice<32, 16>(0, 0);
auto b0 = B.template slice<32, 32>(0, 0);
auto ct_tmp = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
_Pragma("unroll")
for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

const device uchar* sc_base = scales + (size_t)n0 * KG;
for (int g = int(sg_id); g < KG; g += NSG) {
    if (rows == 16 && cols == 32) {
        auto tA = A.template slice<32, 16>(g * 32, 0);
        auto tB = B.template slice<32, 32>(g * 32, 0);
        op.run(tA, tB, ct_tmp);
    } else {
        auto tA = A.slice(g * 32, 0);
        auto tB = B.slice(g * 32, 0);
        op.run(tA, tB, ct_tmp);
    }
    _Pragma("unroll")
    for (uint16_t i = 0; i < ct_tmp.get_capacity(); ++i) {
        if (ct_tmp.is_valid_element(i)) {
            auto idx = ct_tmp.get_multidimensional_index(i);
            const int col = min(int(idx[0]), cols - 1);
            const uint e = uint(sc_base[col * KG + g]);
            // e8m0 as 2^(e - 127); hardware decodes e4m3 directly with no 2^-8 offset.
            const float sc = as_type<float>(e == 0u ? 0x400000u : (e == 255u ? 0x7FC00000u : (e << 23)));
            acc[i] = fma(ct_tmp[i], sc, acc[i]);
        }
    }
}

if constexpr (NSG == 1) {
    _Pragma("unroll")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            if (idx[1] < rows && idx[0] < cols) {
                y[(size_t)(m0 + idx[1]) * N + n0 + idx[0]] = T(acc[i]);
            }
        }
    }
} else {
    if (sg_id > 0) {
        _Pragma("unroll")
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto idx = acc.get_multidimensional_index(i);
                partial[sg_id - 1][idx[1] * 32 + idx[0]] = acc[i];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        _Pragma("unroll")
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto idx = acc.get_multidimensional_index(i);
                if (idx[1] < rows && idx[0] < cols) {
                    float sum = acc[i];
                    const int off = int(idx[1]) * 32 + int(idx[0]);
                    _Pragma("unroll")
                    for (int s = 0; s < NSG - 1; ++s) sum += partial[s][off];
                    y[(size_t)(m0 + idx[1]) * N + n0 + idx[0]] = T(sum);
                }
            }
        }
    }
}

#else
// Cooperative dequant-in-TG path (supports bfloat16 and Metal 4.0 fallback; BM in {16, 32}).
// Shares TG storage between per-SG dequant tiles and K-split partial sums so 6 SGs stay under 21 KB.
const uint lane = thread_index_in_simdgroup;
constexpr int MT = BM / 16;
constexpr int TG_FLOATS = (NSG * 32 * 20) > ((NSG > 1 ? NSG - 1 : 1) * BM * 32)
    ? (NSG * 32 * 20)
    : ((NSG > 1 ? NSG - 1 : 1) * BM * 32);
threadgroup float tg_buf[TG_FLOATS];
threadgroup T* B_sg = (threadgroup T*)tg_buf + sg_id * (32 * 40);

constexpr auto desc = matmul2d_descriptor(
    16, 32, 32, false, true, false,
    matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, execution_simdgroup> op;

const int r0 = min(16, rows);
const int r1 = max(0, min(16, rows - 16));
tensor<device T, dextents<int, 2>, tensor_inline> A0(
    (device T*)x + (size_t)m0 * K, dextents<int, 2>(K, r0), array<int, 2>{1, K});
tensor<device T, dextents<int, 2>, tensor_inline> A1(
    (device T*)x + (size_t)(m0 + min(16, rows - 1)) * K, dextents<int, 2>(K, max(1, r1)), array<int, 2>{1, K});
tensor<threadgroup T, dextents<int, 2>, tensor_inline> B(
    B_sg, dextents<int, 2>(32, 32), array<int, 2>{1, 40});

auto a0 = A0.template slice<32, 16>(0, 0);
auto b0 = B.template slice<32, 32>(0, 0);
auto ct0 = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
auto ct1 = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
_Pragma("unroll")
for (uint16_t i = 0; i < ct0.get_capacity(); ++i) {
    ct0[i] = 0.0f;
    ct1[i] = 0.0f;
}

const int n_local = int(lane);
const bool row_ok = (n0 + n_local) < N;
const int n_clamp = n0 + min(n_local, cols - 1);
const device uint* wp_row = w_q + (size_t)n_clamp * (K / 4);
const device uchar* sc_row = scales + (size_t)n_clamp * KG;
threadgroup T* dst = B_sg + n_local * 40;

for (int g = int(sg_id); g < KG; g += NSG) {
    if (row_ok) {
        const uint e = uint(sc_row[g]);
        const float sc = as_type<float>(e == 0u ? 0x400000u : (e == 255u ? 0x7FC00000u : (e << 23))) * 256.0f;
        const device uint4* wv = (const device uint4*)(wp_row + g * 8);
        const uint4 q0 = wv[0];
        const uint4 q1 = wv[1];
        const uint words[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
        _Pragma("unroll")
        for (int i = 0; i < 8; ++i) {
            const float2 lo = mlxserve_e4m3x2(words[i]);
            const float2 hi = mlxserve_e4m3x2(words[i] >> 8);
            dst[4 * i + 0] = T(lo.x * sc);
            dst[4 * i + 1] = T(hi.x * sc);
            dst[4 * i + 2] = T(lo.y * sc);
            dst[4 * i + 3] = T(hi.y * sc);
        }
    } else {
        _Pragma("unroll")
        for (int i = 0; i < 32; ++i) dst[i] = T(0);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    auto tB = B.template slice<32, 32>(0, 0);
    if (r0 == 16) {
        auto tA0 = A0.template slice<32, 16>(g * 32, 0);
        op.run(tA0, tB, ct0);
    } else {
        auto tA0 = A0.slice(g * 32, 0);
        op.run(tA0, tB, ct0);
    }
    if constexpr (MT > 1) {
        if (r1 == 16) {
            auto tA1 = A1.template slice<32, 16>(g * 32, 0);
            op.run(tA1, tB, ct1);
        } else if (r1 > 0) {
            auto tA1 = A1.slice(g * 32, 0);
            op.run(tA1, tB, ct1);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

threadgroup_barrier(mem_flags::mem_threadgroup);
if constexpr (NSG == 1) {
    _Pragma("unroll")
    for (uint16_t i = 0; i < ct0.get_capacity(); ++i) {
        if (ct0.is_valid_element(i)) {
            auto idx = ct0.get_multidimensional_index(i);
            if (idx[1] < r0 && idx[0] < cols) y[(size_t)(m0 + idx[1]) * N + n0 + idx[0]] = T(ct0[i]);
        }
    }
    if constexpr (MT > 1) {
        if (r1 > 0) {
            _Pragma("unroll")
            for (uint16_t i = 0; i < ct1.get_capacity(); ++i) {
                if (ct1.is_valid_element(i)) {
                    auto idx = ct1.get_multidimensional_index(i);
                    if (idx[1] < r1 && idx[0] < cols) y[(size_t)(m0 + 16 + idx[1]) * N + n0 + idx[0]] = T(ct1[i]);
                }
            }
        }
    }
} else {
    if (sg_id > 0) {
        threadgroup float* part = tg_buf + (sg_id - 1) * (BM * 32);
        _Pragma("unroll")
        for (uint16_t i = 0; i < ct0.get_capacity(); ++i) {
            if (ct0.is_valid_element(i)) {
                auto idx = ct0.get_multidimensional_index(i);
                part[idx[1] * 32 + idx[0]] = ct0[i];
            }
        }
        if constexpr (MT > 1) {
            if (r1 > 0) {
                _Pragma("unroll")
                for (uint16_t i = 0; i < ct1.get_capacity(); ++i) {
                    if (ct1.is_valid_element(i)) {
                        auto idx = ct1.get_multidimensional_index(i);
                        part[(16 + idx[1]) * 32 + idx[0]] = ct1[i];
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        _Pragma("unroll")
        for (uint16_t i = 0; i < ct0.get_capacity(); ++i) {
            if (ct0.is_valid_element(i)) {
                auto idx = ct0.get_multidimensional_index(i);
                if (idx[1] < r0 && idx[0] < cols) {
                    float sum = ct0[i];
                    const int off = int(idx[1]) * 32 + int(idx[0]);
                    _Pragma("unroll")
                    for (int s = 0; s < NSG - 1; ++s) sum += tg_buf[s * (BM * 32) + off];
                    y[(size_t)(m0 + idx[1]) * N + n0 + idx[0]] = T(sum);
                }
            }
        }
        if constexpr (MT > 1) {
            if (r1 > 0) {
                _Pragma("unroll")
                for (uint16_t i = 0; i < ct1.get_capacity(); ++i) {
                    if (ct1.is_valid_element(i)) {
                        auto idx = ct1.get_multidimensional_index(i);
                        if (idx[1] < r1 && idx[0] < cols) {
                            float sum = ct1[i];
                            const int off = (16 + int(idx[1])) * 32 + int(idx[0]);
                            _Pragma("unroll")
                            for (int s = 0; s < NSG - 1; ++s) sum += tg_buf[s * (BM * 32) + off];
                            y[(size_t)(m0 + 16 + idx[1]) * N + n0 + idx[0]] = T(sum);
                        }
                    }
                }
            }
        }
    }
}
#endif
