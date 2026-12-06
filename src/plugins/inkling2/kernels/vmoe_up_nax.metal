// Inkling 2 NAX grouped verify/batched MoE gate_up + soft-capped SwiGLU (BM=16, BN=64 = 32 pairs, BK=64, NSG=4).
// Uses zero-barrier register fast path for cnt==1 tiles and NAX matmul2d(16, 32, 16) x2/barrier for cnt>=2.
// Supports NVFP4 (FMT=0), MXFP4 (1), MXFP8 (2), Affine (3).
// grid (128 * (I / 32), MAX_TILES, 1), threadgroup (128, 1, 1).
using namespace metal;
using namespace mpp::tensor_ops;

const uint tile = threadgroup_position_in_grid.y;
const uint exp_id = TEXP[tile];
if (exp_id == 0xFFFFFFFFu) return;
const uint cnt = TCNT[tile];
if (cnt == 0u) return;

const uint tid = thread_position_in_threadgroup.x;
const uint n0_pair = threadgroup_position_in_grid.x * 32u;
const uint n0 = n0_pair * 2u;

constexpr uint WPR = FMT == 2 ? (uint(K) / 4u) : (uint(K) / 8u);
constexpr uint WBR = (uint(K) * uint(BITS)) / 8u;
constexpr uint SPR = uint(K) / uint(GS);

// Zero-barrier register fast path for single-pick expert tiles.
if (cnt == 1u) {
    const uint pk = TPICK[tile * 16u];
    const uint r0 = pk / uint(KSEL);
    const uint sub = tid & 15u;
    const uint hsg = tid >> 4;
    const device T* x0p = X + size_t(r0) * size_t(K);
    const size_t base_e = size_t(exp_id) * size_t(2 * I) + size_t(n0);
    const device uchar* ws_u8 = (const device uchar*)WS;
    const device S* ws_aff = (const device S*)WS;
    const device S* wb_aff = (const device S*)WB;

    float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = sub * 16u; k < uint(K); k += 256u) {
        const device vec<T, 4>* xp = (const device vec<T, 4>*)(x0p + k);
        const float4 v0 = float4(xp[0]), v1 = float4(xp[1]), v2 = float4(xp[2]), v3 = float4(xp[3]);
        float xr[16] = {
            v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
            v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w,
        };
        const uint c = k >> 4;
        #pragma clang loop unroll(full)
        for (uint u = 0; u < 4u; ++u) {
            const uint pair_j = hsg + u * 8u;
            const size_t row_g = base_e + size_t(pair_j * 2u);
            const size_t row_u = row_g + 1u;
            if constexpr (FMT == 3) {
                ag[u] += msv_ink2_affine_chunk<S, BITS, GS>((const device uchar*)WQ + row_g * WBR, ws_aff + row_g * SPR, wb_aff + row_g * SPR, c, xr);
                au[u] += msv_ink2_affine_chunk<S, BITS, GS>((const device uchar*)WQ + row_u * WBR, ws_aff + row_u * SPR, wb_aff + row_u * SPR, c, xr);
            } else {
                ag[u] += msv_ink2_chunk(FMT, WQ + row_g * WPR, ws_u8 + row_g * SPR, c, xr);
                au[u] += msv_ink2_chunk(FMT, WQ + row_u * WPR, ws_u8 + row_u * SPR, c, xr);
            }
        }
    }
    const float sc = SCALED ? SC[exp_id] : 1.0f;
    const float pr0 = PR[0], pr1 = PR[1], pr2 = PR[2], pr3 = PR[3];
    #pragma clang loop unroll(full)
    for (uint u = 0; u < 4u; ++u) {
        float gsum = ag[u];
        float usum = au[u];
        gsum += simd_shuffle_xor(gsum, 8); gsum += simd_shuffle_xor(gsum, 4); gsum += simd_shuffle_xor(gsum, 2); gsum += simd_shuffle_xor(gsum, 1);
        usum += simd_shuffle_xor(usum, 8); usum += simd_shuffle_xor(usum, 4); usum += simd_shuffle_xor(usum, 2); usum += simd_shuffle_xor(usum, 1);
        if (sub == 0u) {
            const float g = float(T(gsum)) * sc;
            const float up = float(T(usum)) * sc;
            const float capped = (precise::tanh(g * pr0) * pr1) * (precise::tanh(up * pr2) * pr3);
            ACT[size_t(pk) * size_t(I) + n0_pair + hsg + u * 8u] = T(capped / (1.0f + precise::exp(-g)));
        }
    }
    return;
}

const uint sg = simdgroup_index_in_threadgroup;
const uint sg_n = sg & 1u;
const uint sg_k = sg >> 1;

constexpr int BK = 64;
constexpr int WPAD = 72;
constexpr int XPAD = 72;

threadgroup float4 scratch_v[720];
threadgroup float* scratch = (threadgroup float*)scratch_v;
threadgroup uint tg_picks[16];
threadgroup uint tg_rows[16];

threadgroup T* W_tile = (threadgroup T*)scratch;
threadgroup T* X_tile = W_tile + 64 * WPAD;

if (tid < 16u) {
    const uint pk = (tid < cnt) ? TPICK[tile * 16u + tid] : TPICK[tile * 16u];
    tg_picks[tid] = pk;
    tg_rows[tid] = pk / uint(KSEL);
}
for (uint idx = tid; idx < 16u * uint(XPAD); idx += 128u) {
    const uint xr = idx / uint(XPAD);
    if (xr >= cnt) X_tile[idx] = T(0);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

constexpr auto desc = matmul2d_descriptor(
    16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, metal::execution_simdgroup> op;

tensor<threadgroup T, dextents<int, 2>, tensor_inline> A(
    X_tile, dextents<int, 2>{BK, 16}, array<int, 2>{1, XPAD});
tensor<threadgroup T, dextents<int, 2>, tensor_inline> B(
    W_tile, dextents<int, 2>{BK, 64}, array<int, 2>{1, WPAD});

auto tA0 = A.template slice<16, 16>(int(sg_k) * 32, 0);
auto tB0 = B.template slice<16, 32>(int(sg_k) * 32, int(sg_n) * 32);
auto tA1 = A.template slice<16, 16>(int(sg_k) * 32 + 16, 0);
auto tB1 = B.template slice<16, 32>(int(sg_k) * 32 + 16, int(sg_n) * 32);
auto ct_c = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
#pragma clang loop unroll(full)
for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) ct_c[i] = 0.0f;

const uint wr = tid >> 1;
const uint wc = (tid & 1u) << 5;
const size_t w_abs_row = size_t(exp_id) * size_t(2 * I) + size_t(n0) + size_t(wr);
threadgroup T* wdst = W_tile + wr * uint(WPAD) + wc;
const device uchar* WS_u8 = (const device uchar*)WS;
const device S* WS_aff = (const device S*)WS;
const device S* WB_aff = (const device S*)WB;

for (uint k0 = 0; k0 < uint(K); k0 += uint(BK)) {
    for (uint xr = tid >> 4; xr < cnt; xr += 8u) {
        const uint xc = (tid & 15u) << 2;
        const vec<T, 4> xv = *(const device vec<T, 4>*)(X + size_t(tg_rows[xr]) * size_t(K) + k0 + xc);
        *(threadgroup vec<T, 4>*)(X_tile + xr * uint(XPAD) + xc) = xv;
    }
    msv_ink2_vmoe_dequant16<T, S, FMT, BITS, GS>(WQ, WS_u8, WS_aff, WB_aff, w_abs_row, k0 + wc, WPR, WBR, SPR, wdst);
    msv_ink2_vmoe_dequant16<T, S, FMT, BITS, GS>(WQ, WS_u8, WS_aff, WB_aff, w_abs_row, k0 + wc + 16u, WPR, WBR, SPR, wdst + 16u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    op.run(tA0, tB0, ct_c);
    op.run(tA1, tB1, ct_c);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

threadgroup float* C_buf = scratch;
tensor<threadgroup float, dextents<int, 2>, tensor_inline> C(
    C_buf + sg_k * 1024u + sg_n * 32u, dextents<int, 2>{32, 16}, array<int, 2>{1, 64});
ct_c.store(C.template slice<32, 16>(0, 0));
threadgroup_barrier(mem_flags::mem_threadgroup);

const float sc = SCALED ? SC[exp_id] : 1.0f;
const float pr0 = PR[0], pr1 = PR[1], pr2 = PR[2], pr3 = PR[3];
for (uint idx = tid; idx < cnt * 32u; idx += 128u) {
    const uint r = idx >> 5;
    const uint j = idx & 31u;
    const uint c_off = r * 64u + j * 2u;
    const float raw_g = C_buf[c_off] + C_buf[1024u + c_off];
    const float raw_u = C_buf[c_off + 1u] + C_buf[1024u + c_off + 1u];
    const float g = float(T(raw_g)) * sc;
    const float u = float(T(raw_u)) * sc;
    const float capped = (precise::tanh(g * pr0) * pr1) * (precise::tanh(u * pr2) * pr3);
    ACT[size_t(tg_picks[r]) * size_t(I) + n0_pair + j] = T(capped / (1.0f + precise::exp(-g)));
}
