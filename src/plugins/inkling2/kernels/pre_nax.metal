// Inkling 2: NAX wide-prefill stream depth-attention + message mixing for S rows (float4 vectorized, 1 TG per row).
// Justified new NAX kernel family: keeps M1-M4 `pre.metal` byte-identical while moving softmax weights into threadgroup
// memory (eliminating per-thread register spills), using 128-bit float4 loads/stores over D/4 columns, skipping dead
// NORMED writes when WRITE_NORM=0, and emitting compact A [QC, S, D] when A_COMPACT=1 for `norm_nax.metal`.
// HIN [1, S, D] (T), BLK [1, S, NB, D] f32, QY [D, Q] f32, NW0..NW2 [D] (T), BANK [1, S, NBK, D] f32,
// BPART [1, S, D] f32, MQ [D, 4] f32, PR [1] f32 ({ eps }).
// grid (TG, S, 1), threadgroup (TG, 1, 1); D % 4 == 0, TG multiple of 32 dividing D / 4.
const uint t = thread_position_in_threadgroup.x;
const uint row = thread_position_in_grid.y;
const uint S = HIN_shape[1];
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
constexpr uint D4 = D / 4;
constexpr uint ELEMS = D4 / TG;
constexpr uint NSG = TG / 32;
constexpr uint NS = NB + 1;
constexpr uint NM = NBK + 1;
constexpr uint QC = Q > 0 ? Q : 1;
constexpr uint R1 = 1 + Q * NS + MSG * 4 * NM;
constexpr uint R2 = QC + MSG * 4;
constexpr uint MB = 1 + Q * NS;

threadgroup float red1[NSG * R1];
threadgroup float red2[NSG * R2];
threadgroup float fold1[R1];
threadgroup float fold2[R2];
threadgroup float w_tg[QC * NS];
threadgroup float wm_tg[4 * NM];

const size_t ro4 = size_t(row) * D4;
const device vec<T, 4>* hin4 = (const device vec<T, 4>*)HIN + ro4;

float acc[R1];
for (uint r = 0; r < R1; r++) acc[r] = 0.0f;

float4 h_cache[ELEMS];
for (uint k = 0; k < ELEMS; k++) {
    const uint i4 = t + k * TG;
    const uint i = i4 * 4;
    const float4 h = float4(hin4[i4]);
    h_cache[k] = h;
    acc[0] += metal::dot(h, h);
    if constexpr (Q > 0) {
        for (uint j = 0; j < Q; j++) {
            const float4 q = float4(QY[(i + 0) * Q + j], QY[(i + 1) * Q + j], QY[(i + 2) * Q + j], QY[(i + 3) * Q + j]);
            if constexpr (NB > 0) {
                const device float4* blk4 = (const device float4*)BLK + size_t(row) * NB * D4;
                for (uint n = 0; n < NB; n++) acc[1 + j * NS + n] += metal::dot(blk4[size_t(n) * D4 + i4], q);
            }
            acc[1 + j * NS + NB] += metal::dot(h, q);
        }
    }
    if constexpr (MSG != 0) {
        const float4 bp = ((const device float4*)BPART + ro4)[i4];
        const float4 mq0 = *(const device float4*)(MQ + (i + 0) * 4);
        const float4 mq1 = *(const device float4*)(MQ + (i + 1) * 4);
        const float4 mq2 = *(const device float4*)(MQ + (i + 2) * 4);
        const float4 mq3 = *(const device float4*)(MQ + (i + 3) * 4);
        const float4 q0 = float4(mq0.x, mq1.x, mq2.x, mq3.x);
        const float4 q1 = float4(mq0.y, mq1.y, mq2.y, mq3.y);
        const float4 q2 = float4(mq0.z, mq1.z, mq2.z, mq3.z);
        const float4 q3 = float4(mq0.w, mq1.w, mq2.w, mq3.w);
        if constexpr (NBK > 0) {
            const device float4* bank4 = (const device float4*)BANK + size_t(row) * NBK * D4;
            for (uint n = 0; n < NBK; n++) {
                const float4 bk = bank4[size_t(n) * D4 + i4];
                acc[MB + 0 * NM + n] += metal::dot(bk, q0);
                acc[MB + 1 * NM + n] += metal::dot(bk, q1);
                acc[MB + 2 * NM + n] += metal::dot(bk, q2);
                acc[MB + 3 * NM + n] += metal::dot(bk, q3);
            }
        }
        acc[MB + 0 * NM + NBK] += metal::dot(bp, q0);
        acc[MB + 1 * NM + NBK] += metal::dot(bp, q1);
        acc[MB + 2 * NM + NBK] += metal::dot(bp, q2);
        acc[MB + 3 * NM + NBK] += metal::dot(bp, q3);
    }
}

for (uint r = 0; r < R1; r++) {
    const float s = simd_sum(acc[r]);
    if (lane == 0) red1[sg * R1 + r] = s;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint r = t; r < R1; r += TG) {
    float s = 0.0f;
    for (uint g = 0; g < NSG; g++) s += red1[g * R1 + r];
    fold1[r] = s;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const float hs = metal::precise::rsqrt(fold1[0] / float(D) + 1e-6f);
// Compute softmax weights once in threadgroup memory (threads 0..Q-1 and Q..Q+3).
if constexpr (Q > 0) {
    if (t < Q) {
        const uint j = t;
        float vals[NS];
        for (uint n = 0; n < NB; n++) vals[n] = fold1[1 + j * NS + n];
        vals[NB] = fold1[1 + j * NS + NB] * hs;
        float mx = vals[0];
        for (uint n = 1; n < NS; n++) mx = max(mx, vals[n]);
        float tot = 0.0f;
        for (uint n = 0; n < NS; n++) { vals[n] = exp(vals[n] - mx); tot += vals[n]; }
        for (uint n = 0; n < NS; n++) w_tg[j * NS + n] = vals[n] / tot;
    }
}
if constexpr (MSG != 0) {
    if (t >= Q && t < Q + 4) {
        const uint j = t - Q;
        float vals[NM];
        for (uint n = 0; n < NM; n++) vals[n] = fold1[MB + j * NM + n];
        float mx = vals[0];
        for (uint n = 1; n < NM; n++) mx = max(mx, vals[n]);
        float tot = 0.0f;
        for (uint n = 0; n < NM; n++) { vals[n] = exp(vals[n] - mx); tot += vals[n]; }
        for (uint n = 0; n < NM; n++) wm_tg[j * NM + n] = vals[n] / tot;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

float ss[R2];
for (uint r = 0; r < R2; r++) ss[r] = 0.0f;
float4 mine[ELEMS * R2];

for (uint k = 0; k < ELEMS; k++) {
    const uint i4 = t + k * TG;
    const uint dst = k * R2;
    const float4 h = h_cache[k];
    const float4 hn = h * hs;
    if constexpr (WRITE_NORM != 0) {
        ((device float4*)NORMED)[ro4 + i4] = hn;
    }
    if constexpr (Q > 0) {
        for (uint j = 0; j < Q; j++) mine[dst + j] = w_tg[j * NS + NB] * hn;
        if constexpr (NB > 0) {
            const device float4* blk4 = (const device float4*)BLK + size_t(row) * NB * D4;
            for (uint n = 0; n < NB; n++) {
                const float4 bk = blk4[size_t(n) * D4 + i4];
                for (uint j = 0; j < Q; j++) mine[dst + j] = metal::fma(float4(w_tg[j * NS + n]), bk, mine[dst + j]);
            }
        }
        for (uint j = 0; j < Q; j++) ss[j] += metal::dot(mine[dst + j], mine[dst + j]);
    } else {
        mine[dst] = h;
        ss[0] += metal::dot(h, h);
    }
    if constexpr (MSG != 0) {
        const float4 bp = ((const device float4*)BPART + ro4)[i4];
        for (uint j = 0; j < 4; j++) mine[dst + QC + j] = wm_tg[j * NM + NBK] * bp;
        if constexpr (NBK > 0) {
            const device float4* bank4 = (const device float4*)BANK + size_t(row) * NBK * D4;
            for (uint n = 0; n < NBK; n++) {
                const float4 bk = bank4[size_t(n) * D4 + i4];
                for (uint j = 0; j < 4; j++) mine[dst + QC + j] = metal::fma(float4(wm_tg[j * NM + n]), bk, mine[dst + QC + j]);
            }
        }
        for (uint j = 0; j < 4; j++) ss[QC + j] += metal::dot(mine[dst + QC + j], mine[dst + QC + j]);
    }
}

for (uint r = 0; r < R2; r++) {
    const float s = simd_sum(ss[r]);
    if (lane == 0) red2[sg * R2 + r] = s;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint r = t; r < R2; r += TG) {
    float s = 0.0f;
    for (uint g = 0; g < NSG; g++) s += red2[g * R2 + r];
    fold2[r] = s;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

float inv_r[R2];
if constexpr (MSG != 0) {
    for (uint r = 0; r < R2; r++) inv_r[r] = metal::precise::rsqrt(fold2[r] / float(D) + 1e-6f);
} else {
    for (uint r = 0; r < QC; r++) inv_r[r] = metal::precise::rsqrt(fold2[r] / float(D) + PR[0]);
}

for (uint k = 0; k < ELEMS; k++) {
    const uint i4 = t + k * TG;
    const uint src = k * R2;
    if constexpr (MSG != 0) {
        constexpr uint A_OUT = A_COMPACT ? QC : 3;
        for (uint j = 0; j < A_OUT; j++) {
            const uint c = min(j, QC - 1);
            ((device float4*)A)[(size_t(j) * S + row) * D4 + i4] = mine[src + c];
        }
        for (uint j = 0; j < 3; j++) {
            const uint c = min(j, QC - 1);
            const size_t base = (size_t(j) * S + row) * (2 * D4);
            ((device vec<GT, 4>*)BOTH)[base + i4] = vec<GT, 4>(mine[src + c] * inv_r[c]);
            ((device vec<GT, 4>*)BOTH)[base + D4 + i4] = vec<GT, 4>(mine[src + QC + j] * inv_r[QC + j]);
        }
        for (uint j = 0; j < 4; j++) {
            ((device float4*)MSGO)[(size_t(j) * S + row) * D4 + i4] = mine[src + QC + j];
        }
    } else {
        const uint i = i4 * 4;
        for (uint j = 0; j < J; j++) {
            const uint c = min(j, QC - 1);
            const float4 nw = (j == 0) ? float4(float(NW0[i + 0]), float(NW0[i + 1]), float(NW0[i + 2]), float(NW0[i + 3]))
                            : (j == 1) ? float4(float(NW1[i + 0]), float(NW1[i + 1]), float(NW1[i + 2]), float(NW1[i + 3]))
                                       : float4(float(NW2[i + 0]), float(NW2[i + 1]), float(NW2[i + 2]), float(NW2[i + 3]));
            ((device vec<T, 4>*)X)[(size_t(j) * S + row) * D4 + i4] = vec<T, 4>(mine[src + c] * inv_r[c] * nw);
        }
    }
}
