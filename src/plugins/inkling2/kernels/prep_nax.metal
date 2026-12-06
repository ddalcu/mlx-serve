// Inkling 2: NAX wide-prefill attention prep for S rows of a single sequence, stripped over STRIP consecutive rows per TG.
// Justified new NAX kernel family: keeps M1-M4 `prep.metal` byte-identical while stripping STRIP rows per head to read
// KP/VP once per row (instead of KT times), load QS/RS/KW/VW once per strip, replace serial 128-iter norm reductions and
// 16x redundant REL loops with SIMD/warp reductions, emit head-major contiguous Q [1, H, S, HD], and skip f32 GATE on
// sliding layers (WRITE_GATE=0) so `relattn_nax.metal` (`GATED=2`) fuses raw GP sigmoid directly.
// QP, GP [1, S, H * HD], RP [1, S, H * DREL], KP, VP [1, S, HKV * HD] (T, strided); KDY, VDY [1, S, HKV * KT] (T);
// ST [1, KT - 1, >= 2 * HKV * HD] f32; KW, VW [C, KT, 1] (static) or [KT, C] (DYN) (WT); QS [H, HD], RS [H, DREL] (S);
// PR = { qk_clip, rel_clip, eps, tau, conv_scale }.
// grid (ceil(S / STRIP) * HD, H + 2 * HKV + ceil(H * DREL / HD), 1), threadgroup (HD, 1).
// Q [1, H, S, HD] T, GATE [S * H * HD] f32 (only when WRITE_GATE=1), K, V [1, HKV, S, HD] T, REL [1, S, H, DREL] T.
const uint s_idx = threadgroup_position_in_grid.x;
const uint blk = threadgroup_position_in_grid.y;
const uint t = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
constexpr uint NSG = HD / 32;
const uint ROWS = QP_shape[1];
const uint r0 = s_idx * STRIP;
if (r0 >= ROWS) return;
const uint r1 = min(r0 + STRIP, ROWS);
const uint QD = H * HD;
const uint C = HKV * HD;
const uint SW = ST_shape[2];
const float qk_thr = PR[0], rel_thr = PR[1], eps = PR[2], tau = PR[3], cs = PR[4];
threadgroup float sg_sum[2][NSG];

if (blk < H) {
    const uint h = blk;
    const uint c = h * HD + t;
    const float qs_val = float(QS[c]);
    const size_t q_base = size_t(h) * ROWS * HD + t;
    for (uint row = r0; row < r1; row++) {
        const uint p = row & 1u;
        const float mine = float(QP[size_t(row) * QP_strides[1] + c]) * qs_val;
        const float s = simd_sum(mine * mine);
        if (lane == 0) sg_sum[p][sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float n2 = 0.0f;
#pragma clang loop unroll(full)
        for (uint g = 0; g < NSG; g++) n2 += sg_sum[p][g];
        const float f = min(qk_thr / (sqrt(n2) + 1e-6f), 1.0f);
        T q = T(mine * f);
        if (tau != 1.0f) q = T(float(q) * tau);
        Q[q_base + size_t(row) * HD] = q;
        if constexpr (WRITE_GATE != 0) {
            GATE[size_t(row) * QD + c] = 1.0f / (1.0f + exp(-float(GP[size_t(row) * GP_strides[1] + c])));
        }
    }
    return;
}

if (blk < H + 2 * HKV) {
    const uint kv_idx = blk - H;
    const bool is_v = kv_idx >= HKV;
    const uint h = is_v ? kv_idx - HKV : kv_idx;
    const uint c = h * HD + t;
    const uint off = is_v ? C : 0u;
    float sw[KT];
#pragma clang loop unroll(full)
    for (uint j = 0; j < KT; j++) {
        if constexpr (DYN) {
            const uint lag = KT - 1 - j;
            sw[j] = float(is_v ? VW[lag * C + c] : KW[lag * C + c]);
        } else {
            sw[j] = float(is_v ? VW[c * KT + j] : KW[c * KT + j]);
        }
    }
    constexpr uint HIST = (KT > 1) ? (KT - 1) : 1;
    float hist[HIST];
    if constexpr (KT > 1) {
#pragma clang loop unroll(full)
        for (uint m = 0; m < KT - 1; m++) {
            const int p = int(r0) + int(m) - int(KT - 1);
            if (p < 0) hist[m] = ST[uint(int(KT - 1) + p) * SW + off + c];
            else hist[m] = float(is_v ? VP[size_t(p) * VP_strides[1] + c] : KP[size_t(p) * KP_strides[1] + c]);
        }
    }
    const size_t kv_base = size_t(h) * ROWS * HD + t;
    for (uint row = r0; row < r1; row++) {
        const uint p = row & 1u;
        const float x = float(is_v ? VP[size_t(row) * VP_strides[1] + c] : KP[size_t(row) * KP_strides[1] + c]);
        float y = 0.0f;
#pragma clang loop unroll(full)
        for (uint j = 0; j < KT; j++) {
            const float wv = (j + 1 < KT) ? hist[j] : x;
            float wt = sw[j];
            if constexpr (DYN) {
                const uint tap = (row * HKV + h) * KT + (KT - 1 - j);
                wt += float(is_v ? VDY[tap] : KDY[tap]);
            }
            y += wv * wt;
        }
        if constexpr (KT > 1) {
#pragma clang loop unroll(full)
            for (uint m = 0; m + 1 < KT - 1; m++) hist[m] = hist[m + 1];
            hist[KT - 2] = x;
        }
        if constexpr (!DYN) y = float(WT(y));
        const float mine = float(T((y + x) * cs));
        const float s = simd_sum(mine * mine);
        if (lane == 0) sg_sum[p][sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float n2 = 0.0f;
#pragma clang loop unroll(full)
        for (uint g = 0; g < NSG; g++) n2 += sg_sum[p][g];
        const size_t at = kv_base + size_t(row) * HD;
        if (is_v) V[at] = T(mine * rsqrt(n2 / float(HD) + eps));
        else K[at] = T(mine * min(qk_thr / (sqrt(n2) + 1e-6f), 1.0f));
    }
    return;
}

const uint rel_blk = blk - (H + 2 * HKV);
const uint r = rel_blk * HD + t;
if (r >= H * DREL) return;
const uint h = r / DREL;
const uint d = r % DREL;
const float rs_val = float(RS[h * DREL + d]);
const uint rcol = h * DREL + d;
for (uint row = r0; row < r1; row++) {
    const float v = float(RP[size_t(row) * RP_strides[1] + rcol]) * rs_val;
    float n2 = v * v;
#pragma clang loop unroll(full)
    for (uint mask = DREL >> 1; mask >= 1; mask >>= 1) n2 += simd_shuffle_xor(n2, mask);
    const float f = min(rel_thr / (sqrt(n2) + 1e-6f), 1.0f);
    REL[size_t(row) * H * DREL + rcol] = T(v * f);
}
