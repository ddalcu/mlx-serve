// Inkling 2: a visit's stream to its attention inputs for S rows. grid (D or TG, S), threadgroup (TG, 1), TG a multiple
// of 32 that divides D (or D / 4 when VEC4): one thread per stream element (or float4) of a row.
// HIN [1, S, D] is the stream; BLK [1, S, NB, D] f32 the open depth blocks; QY [D, Q] f32 the layer's depth queries
// (Q 0 = the input is the stream itself); NW0..NW2 [D] the J input norms' weights.
// MSG 0: X [J, S, D] T = each input under its weighted RMS norm (eps PR[0]).
// MSG 1 (a later loop pass): BANK [1, S, NBK, D] f32, BPART [1, S, D] f32, MQ [D, 4] f32; A [A_COMPACT ? QC : 3, S, D]
// f32 unnormed inputs, MSGO [4, S, D] f32 messages, BOTH [3, S, 2 D] GT unweighted norms side by side.
// WRITE_NORM 1: NORMED [1, S, D] f32 = the stream's unweighted norm; 0 skips dead NORMED writes on non-boundary visits.
// VEC4 1: float4 loads/stores with softmax weights in threadgroup memory (ONE_TG required).
static_assert(!VEC4 || (ONE_TG && (D % 4 == 0) && ((D / 4) >= TG) && (((D / 4) % TG) == 0)), "VEC4 requires ONE_TG + TG dividing D/4");
const uint t = thread_position_in_threadgroup.x;
const uint e = thread_position_in_grid.x;
const uint row = thread_position_in_grid.y;
const uint S = HIN_shape[1];
const uint ro = row * D;
const uint lane = thread_index_in_simdgroup;
const uint sg = t / 32;
constexpr uint NSG = TG / 32;
constexpr uint NS = NB + 1;
constexpr uint NM = NBK + 1;
constexpr uint QC = Q > 0 ? Q : 1;
constexpr uint R1 = 1 + Q * NS + MSG * 4 * NM;
constexpr uint R2 = QC + MSG * 4;
constexpr uint MB = 1 + Q * NS;
constexpr uint A_ROWS = (A_COMPACT != 0) ? QC : 3u;
threadgroup float red1[NSG * R1];
threadgroup float red2[NSG * R2];
threadgroup float fold1[R1];
threadgroup float fold2[R2];
threadgroup float w_tg[VEC4 ? (QC * NS) : 1];
threadgroup float wm_tg[VEC4 ? (4 * NM) : 1];

if constexpr (VEC4) {
    constexpr uint D4 = D / 4;
    constexpr uint VE = D4 / TG;
    const size_t ro4 = size_t(row) * D4;
    const device vec<T, 4>* hin4 = (const device vec<T, 4>*)HIN + ro4;
    float acc[R1];
    for (uint r = 0; r < R1; r++) acc[r] = 0.0f;
    float4 h_cache[VE];
    for (uint k = 0; k < VE; k++) {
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
    float4 mine[VE * R2];
    for (uint k = 0; k < VE; k++) {
        const uint i4 = t + k * TG;
        const uint dst = k * R2;
        const float4 h = h_cache[k];
        const float4 hn = h * hs;
        if constexpr (WRITE_NORM != 0) ((device float4*)NORMED)[ro4 + i4] = hn;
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
        device float4* a4 = (device float4*)A;
        device float4* msgo4 = (device float4*)MSGO;
        device vec<GT, 4>* both4 = (device vec<GT, 4>*)BOTH;
        for (uint k = 0; k < VE; k++) {
            const uint i4 = t + k * TG;
            const uint src = k * R2;
            for (uint j = 0; j < A_ROWS; j++) {
                const uint c = min(j, QC - 1);
                a4[(size_t(j) * S + row) * D4 + i4] = mine[src + c];
            }
            for (uint j = 0; j < 3; j++) {
                const uint c = min(j, QC - 1);
                const size_t b_base = (size_t(j) * S + row) * 2 * D4 + i4;
                both4[b_base] = vec<GT, 4>(mine[src + c] * inv_r[c]);
                both4[b_base + D4] = vec<GT, 4>(mine[src + QC + j] * inv_r[QC + j]);
            }
            for (uint j = 0; j < 4; j++) msgo4[(size_t(j) * S + row) * D4 + i4] = mine[src + QC + j];
        }
    } else {
        for (uint r = 0; r < QC; r++) inv_r[r] = metal::precise::rsqrt(fold2[r] / float(D) + PR[0]);
        device vec<T, 4>* x4 = (device vec<T, 4>*)X;
        for (uint k = 0; k < VE; k++) {
            const uint i4 = t + k * TG;
            const uint src = k * R2;
            for (uint j = 0; j < J; j++) {
                const uint c = min(j, QC - 1);
                const float4 nw = float4(j == 0 ? ((const device vec<T, 4>*)NW0)[i4] : (j == 1 ? ((const device vec<T, 4>*)NW1)[i4] : ((const device vec<T, 4>*)NW2)[i4]));
                x4[(size_t(j) * S + row) * D4 + i4] = vec<T, 4>(mine[src + c] * inv_r[c] * nw);
            }
        }
    }
    return;
}

float acc[R1];
for (uint r = 0; r < R1; r++) acc[r] = 0.0f;
for (uint i = t; i < D; i += TG) {
    const float h = float(HIN[ro + i]);
    acc[0] += h * h;
    for (uint j = 0; j < Q; j++) {
        const float q = float(QY[i * Q + j]);
        for (uint n = 0; n < NB; n++) acc[1 + j * NS + n] += float(BLK[(row * NB + n) * D + i]) * q;
        acc[1 + j * NS + NB] += h * q;
    }
    if (MSG) for (uint j = 0; j < 4; j++) {
        const float q = float(MQ[i * 4 + j]);
        for (uint n = 0; n < NBK; n++) acc[MB + j * NM + n] += float(BANK[(row * NBK + n) * D + i]) * q;
        acc[MB + j * NM + NBK] += float(BPART[ro + i]) * q;
    }
}
for (uint r = 0; r < R1; r++) {
    acc[r] = simd_sum(acc[r]);
    if (lane == 0) red1[sg * R1 + r] = acc[r];
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint r = t; r < R1; r += TG) {
    float s = 0.0f;
    for (uint g = 0; g < NSG; g++) s += red1[g * R1 + r];
    fold1[r] = s;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint r = 0; r < R1; r++) acc[r] = fold1[r];
const float hs = metal::precise::rsqrt(acc[0] / float(D) + 1e-6f);
// Each query's softmax over its sources, the live one last.
float w[QC * NS];
for (uint j = 0; j < Q; j++) {
    acc[1 + j * NS + NB] *= hs;
    float mx = acc[1 + j * NS];
    for (uint n = 1; n < NS; n++) mx = max(mx, acc[1 + j * NS + n]);
    float tot = 0.0f;
    for (uint n = 0; n < NS; n++) { w[j * NS + n] = exp(acc[1 + j * NS + n] - mx); tot += w[j * NS + n]; }
    for (uint n = 0; n < NS; n++) w[j * NS + n] /= tot;
}
float wm[4 * NM];
if (MSG) for (uint j = 0; j < 4; j++) {
    float mx = acc[MB + j * NM];
    for (uint n = 1; n < NM; n++) mx = max(mx, acc[MB + j * NM + n]);
    float tot = 0.0f;
    for (uint n = 0; n < NM; n++) { wm[j * NM + n] = exp(acc[MB + j * NM + n] - mx); tot += wm[j * NM + n]; }
    for (uint n = 0; n < NM; n++) wm[j * NM + n] /= tot;
}
constexpr uint ELEMS = ONE_TG ? (D / TG) : 1;
float ss[R2], mine[ELEMS * R2];
for (uint r = 0; r < R2; r++) ss[r] = 0.0f;
for (uint i = t, k = 0; i < D; i += TG, k++) {
    const float h = float(HIN[ro + i]);
    const uint dst = ONE_TG ? k * R2 : 0u;
    for (uint j = 0; j < QC; j++) {
        float a = h;
        if (Q > 0) {
            a = 0.0f;
            for (uint n = 0; n < NB; n++) a += w[j * NS + n] * float(BLK[(row * NB + n) * D + i]);
            a += w[j * NS + NB] * (h * hs);
        }
        ss[j] += a * a;
        if (ONE_TG || i == e) mine[dst + j] = a;
    }
    if (MSG) for (uint j = 0; j < 4; j++) {
        float m = 0.0f;
        for (uint n = 0; n < NBK; n++) m += wm[j * NM + n] * float(BANK[(row * NBK + n) * D + i]);
        m += wm[j * NM + NBK] * float(BPART[ro + i]);
        ss[QC + j] += m * m;
        if (ONE_TG || i == e) mine[dst + QC + j] = m;
    }
}
for (uint r = 0; r < R2; r++) {
    ss[r] = simd_sum(ss[r]);
    if (lane == 0) red2[sg * R2 + r] = ss[r];
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint r = t; r < R2; r += TG) {
    float s = 0.0f;
    for (uint g = 0; g < NSG; g++) s += red2[g * R2 + r];
    fold2[r] = s;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint r = 0; r < R2; r++) ss[r] = fold2[r] / float(D);
if constexpr (ONE_TG) {
    for (uint i = t, k = 0; i < D; i += TG, k++) {
        const uint src = k * R2;
        if constexpr (WRITE_NORM != 0) NORMED[ro + i] = float(HIN[ro + i]) * hs;
        if (MSG) {
            for (uint j = 0; j < A_ROWS; j++) {
                const uint c = min(j, QC - 1);
                A[(j * S + row) * D + i] = mine[src + c];
            }
            for (uint j = 0; j < 3; j++) {
                const uint c = min(j, QC - 1);
                BOTH[(j * S + row) * 2 * D + i] = GT(mine[src + c] * metal::precise::rsqrt(ss[c] + 1e-6f));
                BOTH[(j * S + row) * 2 * D + D + i] = GT(mine[src + QC + j] * metal::precise::rsqrt(ss[QC + j] + 1e-6f));
            }
            for (uint j = 0; j < 4; j++) MSGO[(j * S + row) * D + i] = mine[src + QC + j];
        } else {
            for (uint j = 0; j < J; j++) {
                const uint c = min(j, QC - 1);
                const float nw = float(j == 0 ? NW0[i] : (j == 1 ? NW1[i] : NW2[i]));
                X[(j * S + row) * D + i] = T(mine[src + c] * metal::precise::rsqrt(ss[c] + PR[0]) * nw);
            }
        }
    }
} else {
    if constexpr (WRITE_NORM != 0) NORMED[ro + e] = float(HIN[ro + e]) * hs;
    if (MSG) {
        for (uint j = 0; j < A_ROWS; j++) {
            const uint c = min(j, QC - 1);
            A[(j * S + row) * D + e] = mine[c];
        }
        for (uint j = 0; j < 3; j++) {
            const uint c = min(j, QC - 1);
            BOTH[(j * S + row) * 2 * D + e] = GT(mine[c] * metal::precise::rsqrt(ss[c] + 1e-6f));
            BOTH[(j * S + row) * 2 * D + D + e] = GT(mine[QC + j] * metal::precise::rsqrt(ss[QC + j] + 1e-6f));
        }
        for (uint j = 0; j < 4; j++) MSGO[(j * S + row) * D + e] = mine[QC + j];
    } else {
        for (uint j = 0; j < J; j++) {
            const uint c = min(j, QC - 1);
            const float nw = float(j == 0 ? NW0[e] : (j == 1 ? NW1[e] : NW2[e]));
            X[(j * S + row) * D + e] = T(mine[c] * metal::precise::rsqrt(ss[c] + PR[0]) * nw);
        }
    }
}
