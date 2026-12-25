// Adapted from Sushi, MIT. Copyright (c) 2026 Theinruj Toranavikrai and David Dalcu.
// Register-direct 8-SG Metal 4 NAX QSA prefill for sym_i8 KV (D=256, gqa 1..16, 8192 B TG SRAM).
static_assert(GS == 32 || GS == 16 || GS == 8, "msv_qsa_nax_sym8 requires GS in {32, 16, 8}");
constexpr uint BD = 256u;
constexpr float v_shift = 128.0f;

const int qL = q_shape[2], kL = k_shape[2], Hq = q_shape[1], Hk = k_shape[1];
const int gqa = Hq / Hk;
const int KB = blocks_shape[2];

const uint s = threadgroup_position_in_grid.x;
const uint hk = threadgroup_position_in_grid.y;
const uint bb = threadgroup_position_in_grid.z;
const uint tid = thread_index_in_threadgroup;
const uint sg = tid >> 5u;
const uint lane = tid & 31u;

const int p = kL - qL + int(s);
const int complete = (p + 1) / RATIO;
const int sel_blks = min(complete, KB);
const int sel_len = sel_blks * RATIO;
const int tail_start = complete * RATIO;
const int L = sel_len + p + 1 - tail_start;

const device int* id_row = blocks + (size_t)bb * (size_t)blocks_strides[0] + (size_t)s * (size_t)blocks_strides[1];
const device uint32_t* Kp = k + (size_t)bb * (size_t)k_strides[0] + (size_t)hk * (size_t)k_strides[1];
const device uint32_t* Vp = v + (size_t)bb * (size_t)v_strides[0] + (size_t)hk * (size_t)v_strides[1];
const device half* Kscp = ksc + (size_t)bb * (size_t)ksc_strides[0] + (size_t)hk * (size_t)ksc_strides[1];
const device half* Vscp = vsc + (size_t)bb * (size_t)vsc_strides[0] + (size_t)hk * (size_t)vsc_strides[1];
const size_t k_row_u32 = (size_t)k_strides[2];
const size_t v_row_u32 = (size_t)v_strides[2];
const size_t ksc_row = (size_t)ksc_strides[2];
const size_t vsc_row = (size_t)vsc_strides[2];

const device T* Qp = q + (size_t)bb * (size_t)q_strides[0] + (size_t)(int(hk) * gqa) * (size_t)q_strides[1] + (size_t)s * (size_t)q_strides[2];
const uint r = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
const uint c = (((lane >> 2u) & 2u) | (lane & 1u)) * 4u;
const uint d = sg * 32u;
const uint h = tid >> 4u;
const uint sub = tid & 15u;

const uint k_grp  = (GS == 32) ? sg : ((GS == 16) ? (sg * 2u + (c >> 3u)) : (sg * 4u + (c >> 2u)));
const uint v_grp0 = (GS == 32) ? sg : ((GS == 16) ? (sg * 2u)             : (sg * 4u + (c >> 3u)));
const uint v_grp1 = (GS == 32) ? sg : ((GS == 16) ? (sg * 2u + 1u)        : (sg * 4u + 2u + (c >> 3u)));

// Exact 8192 B threadgroup scratch (4+ TG per 32 KiB core).
alignas(16) threadgroup float scratch[2048];

// QSAFE: one half-simdgroup scans each head before the cooperative half cast.
// Reuse score scratch and restore the head magnitude in FP32 softmax.
float qmax = 0.0f;
if (h < uint(gqa)) {
    const device T* row = Qp + (size_t)h * (size_t)q_strides[1];
    MSV_QSA_SYM8_UNROLL for (uint i = 0; i < BD; i += 64u) {
        const float4 x = abs(float4(*reinterpret_cast<const device vec<T, 4>*>(row + i + sub * 4u)));
        qmax = max(qmax, max(max(x.x, x.y), max(x.z, x.w)));
    }
}
for (ushort step = 8; step; step >>= 1) qmax = max(qmax, metal::simd_shuffle_xor(qmax, step));
const float qscale = max(1.0f, qmax * (1.0f / 16384.0f));
if (sub == 0u) scratch[h] = 1.0f / qscale;
threadgroup_barrier(mem_flags::mem_threadgroup);

constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
auto qa = qk_op.template get_left_input_cooperative_tensor<half, half, float>();
auto kb = qk_op.template get_right_input_cooperative_tensor<half, half, float>();
MSV_QSA_SYM8_UNROLL for (uint i = 0; i < 4u; ++i) {
    const uint qh = r + 8u * (i & 1u);
    half4 xh = half4(0.0h);
    if (qh < uint(gqa)) {
        const device T* qrow = Qp + (size_t)qh * (size_t)q_strides[1] + d + c * 2u + 4u * (i / 2u);
        const vec<T, 4> xb = *reinterpret_cast<const device vec<T, 4>*>(qrow);
        xh = half4(float4(xb) * scratch[qh]);
    }
    MSV_QSA_SYM8_UNROLL for (uint j = 0; j < 4u; ++j) qa[i * 4u + j] = xh[j];
}

threadgroup_barrier(mem_flags::mem_threadgroup);

constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, 32, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;
auto pa = pv_op.template get_left_input_cooperative_tensor<half, half, float>();
auto vb = pv_op.template get_right_input_cooperative_tensor<half, half, float>();
auto acc = pv_op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(pa)>,
    metal::remove_addrspace_t<decltype(vb)>, float>();
MSV_QSA_SYM8_UNROLL for (uint i = 0; i < 16u; ++i) acc[i] = 0.0f;

float peak = -INFINITY, z = 0.0f;
const float attn_scale = scl[0] * qscale;

for (int b = 0; b < L; b += 32) {
    const int vi = b + int(lane);
    uint my_valid = 0u;
    uint my_pr = 0u;
    if (vi < L) {
        const int pos = msv_qsa_sym8_pos(id_row, vi, sel_len, tail_start, RATIO);
        if (pos >= 0 && pos <= p) {
            my_valid = 1u;
            my_pr = uint(pos);
        }
    }

    auto st = qk_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(qa)>,
        metal::remove_addrspace_t<decltype(kb)>, float>();
    MSV_QSA_SYM8_UNROLL for (uint i = 0; i < 16u; ++i) st[i] = 0.0f;

    uint pr4[4];
    MSV_QSA_SYM8_UNROLL for (uint i = 0; i < 4u; ++i) {
        const uint pr_i = metal::simd_shuffle(my_pr, ushort(r + 8u * i));
        pr4[i] = pr_i;
        const half ks = Kscp[(size_t)pr_i * ksc_row + k_grp];
        const device uchar* kp = reinterpret_cast<const device uchar*>(Kp + (size_t)pr_i * k_row_u32);
        const uint2 raw = *reinterpret_cast<const device uint2*>(kp + d + c * 2u);
        const half4 x0 = msv_qsa_sym8_unpack(raw.x, ks);
        const half4 x1 = msv_qsa_sym8_unpack(raw.y, ks);
        MSV_QSA_SYM8_UNROLL for (uint j = 0; j < 4u; ++j) {
            kb[i * 4u + j] = x0[j];
            kb[16u + i * 4u + j] = x1[j];
        }
    }
    qk_op.run(qa, kb, st);

    float score[2];
    MSV_QSA_SYM8_UNROLL for (uint aa = 0; aa < 2u; ++aa) {
        MSV_QSA_SYM8_UNROLL for (uint i = 0; i < 2u; ++i) {
            const uint u = aa * 8u + i * 4u;
            *reinterpret_cast<threadgroup float4*>(scratch + sg * 256u + (r + i * 8u) * 16u + c) =
                float4(st[u], st[u + 1u], st[u + 2u], st[u + 3u]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float dot = 0.0f;
        MSV_QSA_SYM8_UNROLL for (uint i = 0; i < 8u; ++i) dot += scratch[i * 256u + tid];
        const bool col_valid = metal::simd_shuffle(my_valid, ushort(aa * 16u + sub)) != 0u;
        score[aa] = col_valid ? (dot * attn_scale) : -INFINITY;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float next = max(peak, max(score[0], score[1]));
    for (ushort step = 8; step; step >>= 1) next = max(next, metal::simd_shuffle_xor(next, step));
    const float alpha = (z > 0.0f && next != -INFINITY) ? precise::exp(peak - next) : (metal::isnan(z) ? z : 0.0f);
    float sum = 0.0f;
    MSV_QSA_SYM8_UNROLL for (uint aa = 0; aa < 2u; ++aa) {
        const float p_val = (score[aa] != -INFINITY) ? ((next != -INFINITY) ? precise::exp(score[aa] - next) : score[aa]) : 0.0f;
        scratch[aa * 256u + tid] = p_val;
        sum += p_val;
    }
    for (ushort step = 8; step; step >>= 1) sum += metal::simd_shuffle_xor(sum, step);
    z = z * alpha + sum;
    if (next != -INFINITY) peak = next;
    if (sub == h) scratch[512u + tid] = alpha;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float a0 = scratch[512u + r * 17u];
    const float a1 = scratch[512u + (r + 8u) * 17u];
    MSV_QSA_SYM8_UNROLL for (uint i = 0; i < 16u; ++i) acc[i] *= ((i / 4u) & 1u) ? a1 : a0;

    MSV_QSA_SYM8_UNROLL for (uint i = 0; i < 4u; ++i) {
        const float4 pv_p = *reinterpret_cast<threadgroup float4*>(scratch + (i / 2u) * 256u + (r + 8u * (i & 1u)) * 16u + c);
        const half4 ph = half4(pv_p * v_shift);
        MSV_QSA_SYM8_UNROLL for (uint j = 0; j < 4u; ++j) pa[i * 4u + j] = ph[j];
    }

    MSV_QSA_SYM8_UNROLL for (uint rk = 0; rk < 4u; ++rk) {
        const uint kv = pr4[rk];
        const device half* vsp = Vscp + (size_t)kv * vsc_row;
        half vsc0, vsc1;
        if constexpr (GS == 32) {
            vsc0 = vsp[v_grp0];
            vsc1 = vsc0;
        } else if constexpr (GS == 16) {
            const half2 vs = *reinterpret_cast<const device half2*>(vsp + v_grp0);
            vsc0 = vs.x;
            vsc1 = vs.y;
        } else {
            vsc0 = vsp[v_grp0];
            vsc1 = vsp[v_grp1];
        }
        const device uchar* vp = reinterpret_cast<const device uchar*>(Vp + (size_t)kv * v_row_u32);
        const uint raw0 = *reinterpret_cast<const device uint*>(vp + d + c);
        const uint raw1 = *reinterpret_cast<const device uint*>(vp + d + c + 16u);
        const half4 v0 = msv_qsa_sym8_unpack(raw0, vsc0);
        const half4 v1 = msv_qsa_sym8_unpack(raw1, vsc1);
        const uint base_v = (rk >> 1u) * 16u + (rk & 1u) * 4u;
        MSV_QSA_SYM8_UNROLL for (uint j = 0; j < 4u; ++j) {
            vb[base_v + j] = v0[j];
            vb[base_v + 8u + j] = v1[j];
        }
    }
    pv_op.run(pa, vb, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

if (sub == 0u) scratch[h] = z;
threadgroup_barrier(mem_flags::mem_threadgroup);
const size_t out_h_stride = (size_t)qL * BD;
const size_t out_base = ((size_t)bb * (size_t)Hq + (size_t)(int(hk) * gqa)) * out_h_stride + (size_t)s * BD;
MSV_QSA_SYM8_UNROLL for (uint i = 0; i < 16u; ++i) {
    const uint head = r + 8u * ((i / 4u) & 1u);
    if (head < uint(gqa)) {
        const float denom = scratch[head] * v_shift;
        out[out_base + (size_t)head * out_h_stride + d + c + 16u * (i / 8u) + (i & 3u)] =
            T(denom == 0.0f ? 0.0f : (acc[i] / denom));
    }
}
