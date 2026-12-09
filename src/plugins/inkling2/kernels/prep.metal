// Inkling 2: what the attention read needs from a visit's projections for S rows.
// STRIP == 0: grid (H * HD + 2 * HKV * HD + tail, S), threadgroup (HD, 1); one thread per output element of a row.
// STRIP > 0 (wide single-sequence non-tree prefill): grid (ceil(S / STRIP) * HD, H + 2 * HKV + rel_blks, 1),
// threadgroup (HD, 1); each TG walks STRIP consecutive rows so KP/VP are read once per row and QS/RS/KW/VW stay cached.
// Q: [1, S, H, HD] (HEAD_MAJOR == 0) or head-major [1, H, S, HD] (HEAD_MAJOR == 1); GATE [S * H * HD] f32 when
// WRITE_GATE != 0 (0 skips GATE when relattn_nax reads raw strided GP with GATED == 2).
// K, V [1, HKV, S, HD] T; WIDE: REL [1, S, H, DREL] T; else: BIAS [1, H, 1, KV] T.
static_assert(STRIP == 0 || (WIDE && !TREE && (HD % 32 == 0)), "STRIP requires WIDE, !TREE, and HD % 32 == 0");
const uint t = thread_position_in_threadgroup.x;
const uint ROWS = QP_shape[1];
const uint QD = H * HD;
const uint C = HKV * HD;
const uint SW = ST_shape[2];
const uint lane = thread_index_in_simdgroup;
const uint sg = t / 32;
constexpr uint NSG = (HD + 31) / 32;
const float qk_thr = PR[0], rel_thr = PR[1], eps = PR[2], tau = PR[3], cs = PR[4];
// Double-buffered SIMD-group reduction slots: avoids a second barrier per row in the STRIP loop.
threadgroup float sg_sum[2][NSG];

if constexpr (STRIP > 0) {
    const uint strip = threadgroup_position_in_grid.x;
    const uint blk = threadgroup_position_in_grid.y;
    const uint r0 = strip * STRIP;
    const uint r1 = min(r0 + STRIP, ROWS);
    if (r0 >= ROWS) return;

    if (blk < H) {
        const uint h = blk;
        const uint col = h * HD + t;
        const float qs_val = float(QS[col]);
        const size_t q_base = size_t(h) * ROWS * HD + t;
        for (uint row = r0; row < r1; row++) {
            const uint p = row & 1u;
            const float mine = float(QP[size_t(row) * QP_strides[1] + col]) * qs_val;
            const float s = simd_sum(mine * mine);
            if (lane == 0) sg_sum[p][sg] = s;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float n2 = 0.0f;
#pragma clang loop unroll(full)
            for (uint g = 0; g < NSG; g++) n2 += sg_sum[p][g];
            const float f = min(qk_thr / (sqrt(n2) + 1e-6f), 1.0f);
            T q = T(mine * f);
            if (tau != 1.0f) q = T(float(q) * tau);
            if constexpr (HEAD_MAJOR != 0) Q[q_base + size_t(row) * HD] = q;
            else Q[size_t(row) * QD + col] = q;
            if constexpr (WRITE_GATE != 0) {
                GATE[size_t(row) * QD + col] = 1.0f / (1.0f + exp(-float(GP[size_t(row) * GP_strides[1] + col])));
            }
        }
        return;
    }

    const uint kv_idx = blk - H;
    if (kv_idx < 2 * HKV) {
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
    const uint rcol = h * DREL + d;
    const float rs_val = float(RS[rcol]);
    for (uint row = r0; row < r1; row++) {
        const float v = float(RP[size_t(row) * RP_strides[1] + rcol]) * rs_val;
        float n2 = 0.0f;
        if constexpr (DREL <= 32 && (DREL & (DREL - 1)) == 0) {
            n2 = v * v;
#pragma clang loop unroll(full)
            for (uint mask = DREL >> 1; mask >= 1; mask >>= 1) n2 += simd_shuffle_xor(n2, mask);
        } else {
            const size_t rp_in = size_t(row) * RP_strides[1] + h * DREL;
            for (uint j = 0; j < DREL; j++) {
                const float vj = float(RP[rp_in + j]) * float(RS[h * DREL + j]);
                n2 += vj * vj;
            }
        }
        const float f = min(rel_thr / (sqrt(n2) + 1e-6f), 1.0f);
        REL[size_t(row) * H * DREL + rcol] = T(v * f);
    }
    return;
}

const uint i = thread_position_in_grid.x;
const uint row = thread_position_in_grid.y;
const uint RPS = ROWS / ST_shape[0];
const uint pos = row % RPS;
const uint R = RJ_shape[1];
if (i < QD) {
    const uint at = row * QD + i;
    const float mine = float(QP[size_t(row) * QP_strides[1] + i]) * float(QS[i]);
    const float s = simd_sum(mine * mine);
    if (lane == 0) sg_sum[0][sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float n2 = 0.0f;
    for (uint g = 0; g < NSG; g++) n2 += sg_sum[0][g];
    const float f = min(qk_thr / (sqrt(n2) + 1e-6f), 1.0f);
    T q = T(mine * f);
    if (tau != 1.0f) q = T(float(q) * tau);
    if constexpr (HEAD_MAJOR != 0) Q[(size_t(i / HD) * ROWS + row) * HD + (i % HD)] = q;
    else Q[at] = q;
    if constexpr (WRITE_GATE != 0) GATE[at] = 1.0f / (1.0f + exp(-float(GP[size_t(row) * GP_strides[1] + i])));
    return;
}
uint r = i - QD;
if (r < 2 * C) {
    const bool is_v = r >= C;
    const uint c = is_v ? r - C : r;
    const uint h = c / HD;
    const uint off = is_v ? C : 0u;
    const float x = float(is_v ? VP[size_t(row) * VP_strides[1] + c] : KP[size_t(row) * KP_strides[1] + c]);
    const uint slot = row / RPS;
    float y = 0.0f;
    for (uint j = 0; j < KT; j++) {
        // Tap j reads row `pos + j` of [the slot's ST | its rows], or walks PARENT on a tree.
        int p;
        if constexpr (TREE) {
            p = int(pos);
            for (uint stp = 0; stp < KT - 1 - j; ++stp) p = (p >= 0) ? PARENT[slot * RPS + uint(p)] : (p - 1);
        } else {
            p = int(pos) + int(j) - int(KT - 1);
        }
        float wv = x;
        if (p < 0) wv = ST[(slot * (KT - 1) + uint(int(KT - 1) + p)) * SW + off + c];
        else if (j + 1 < KT) wv = float(is_v ? VP[size_t(slot * RPS + uint(p)) * VP_strides[1] + c] : KP[size_t(slot * RPS + uint(p)) * KP_strides[1] + c]);
        float wt;
        if (DYN) {
            const uint lag = KT - 1 - j;
            const uint tap = (row * HKV + h) * KT + lag;
            wt = float(is_v ? VW[lag * C + c] : KW[lag * C + c]) + float(is_v ? VDY[tap] : KDY[tap]);
        } else {
            wt = float(is_v ? VW[c * KT + j] : KW[c * KT + j]);
        }
        y += wv * wt;
    }
    if (!DYN) y = float(WT(y));
    const float mine = float(T((y + x) * cs));
    const float s = simd_sum(mine * mine);
    if (lane == 0) sg_sum[0][sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float n2 = 0.0f;
    for (uint g = 0; g < NSG; g++) n2 += sg_sum[0][g];
    const uint at = (h * ROWS + row) * HD + c % HD;
    if (is_v) V[at] = T(mine * rsqrt(n2 / float(HD) + eps));
    else K[at] = T(mine * min(qk_thr / (sqrt(n2) + 1e-6f), 1.0f));
    return;
}
r -= 2 * C;
// A head's relative states, clipped.
const uint KV = WIDE ? 0u : uint(PR[5]);
const uint h = WIDE ? r / DREL : r / KV;
if (!WIDE) {
    const uint col = r % KV;
    // Key `col` sits R - KV + col columns into the logits; keys past R are zero.
    if (col + R < KV) {
        BIAS[r] = T(0.0f);
        return;
    }
}
const uint rp = row * H * DREL + h * DREL;
const size_t rp_in = size_t(row) * RP_strides[1] + h * DREL;
float n2 = 0.0f;
for (uint j = 0; j < DREL; j++) {
    const float v = float(RP[rp_in + j]) * float(RS[h * DREL + j]);
    n2 += v * v;
}
const float f = min(rel_thr / (sqrt(n2) + 1e-6f), 1.0f);
if (WIDE) {
    const uint j = r % DREL;
    REL[rp + j] = T(float(RP[rp_in + j]) * float(RS[h * DREL + j]) * f);
    return;
}
const uint col = r % KV;
const uint d = col + R - KV;
float dot = 0.0f;
for (uint j = 0; j < DREL; j++) dot += float(T(float(RP[rp_in + j]) * float(RS[h * DREL + j]) * f)) * RJ[j * R + d];
BIAS[r] = T(dot * tau);
