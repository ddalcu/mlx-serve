// MXFP8 cooperative TG-dequant matmul2d(16, 32, 32) NAX kernel for 9..32 rows on M5 (macOS 26.2+; BM in {16, 32}).
// Uses 16x32x32 tiles with TG staging (e4m3->T once per K-group, shared with K-split partials so 6 SGs stay under 21 KB).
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
