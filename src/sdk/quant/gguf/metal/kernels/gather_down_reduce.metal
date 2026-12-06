// Fused MoE down projection + weighted sum over K_EXP experts per token (+ optional sigmoid-gated shared expert):
// stages the IQ grid once per threadgroup across all K_EXP experts and writes [B*S, N] directly.
const uint lid = thread_index_in_simdgroup;
const uint r0 = (threadgroup_position_in_grid.y * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup) * RPT;
const uint nu = K / UNIT;
const uint z = threadgroup_position_in_grid.z;
#if HAS_SHARED
const T g_sh = T(1.0f / (1.0f + exp(-float(logit[z]))));
#endif
if (UNIT == 32 && nu == 16 && (RPT % 2) == 0) {
    const uint g = lid >> 4;
    const uint u = lid & 15;
    float sum[RPT / 2] = {0};
    for (uint e_i = 0; e_i < K_EXP; e_i++) {
        const device T *xe = x + (size_t(z) * K_EXP + e_i) * K;
        const device uint8_t *we = w + size_t(ids[size_t(z) * K_EXP + e_i]) * N * ROWB;
        const T wt = wts[size_t(z) * K_EXP + e_i];
        GgDotR o;
        for (uint i = 0; i < 8; i++) o.x[i] = float4(*(const device vec<T, 4> *)(xe + u * 32 + 4 * i));
        for (uint rr = 0; rr < RPT / 2; rr++) {
            const uint row = r0 + g + 2 * rr;
            if (row >= N) break;
            o.acc = 0.0f;
            DEQ_AT(we, row, u / UPB, u % UPB, o);
            float s = o.acc.x + o.acc.y + o.acc.z + o.acc.w;
            s += simd_shuffle_xor(s, 8);
            s += simd_shuffle_xor(s, 4);
            s += simd_shuffle_xor(s, 2);
            s += simd_shuffle_xor(s, 1);
            if (u == 0) sum[rr] += float(T(T(s) * wt));
        }
    }
    if (u == 0) {
        for (uint rr = 0; rr < RPT / 2; rr++) {
            const uint row = r0 + g + 2 * rr;
            if (row < N) {
#if HAS_SHARED
                out[size_t(z) * N + row] = T(float(T(sum[rr])) + float(T(g_sh * shared[size_t(z) * N + row])));
#else
                out[size_t(z) * N + row] = T(sum[rr]);
#endif
            }
        }
    }
} else if (UNIT == 32 && (nu % 32) == 0) {
    float sum[RPT] = {0};
    for (uint e_i = 0; e_i < K_EXP; e_i++) {
        const device T *xe = x + (size_t(z) * K_EXP + e_i) * K;
        const device uint8_t *we = w + size_t(ids[size_t(z) * K_EXP + e_i]) * N * ROWB;
        const T wt = wts[size_t(z) * K_EXP + e_i];
        float acc[RPT] = {0};
        for (uint u = lid; u < nu; u += threads_per_simdgroup) {
            GgDotR o;
            for (uint i = 0; i < 8; i++) o.x[i] = float4(*(const device vec<T, 4> *)(xe + u * 32 + 4 * i));
            for (uint r = 0; r < RPT; r++) {
                if (r0 + r >= N) break;
                o.acc = 0.0f;
                DEQ_AT(we, r0 + r, u / UPB, u % UPB, o);
                acc[r] += o.acc.x + o.acc.y + o.acc.z + o.acc.w;
            }
        }
        for (uint r = 0; r < RPT; r++) {
            const float s = simd_sum(acc[r]);
            if (lid == 0 && r0 + r < N) sum[r] += float(T(T(s) * wt));
        }
    }
    if (lid == 0) {
        for (uint r = 0; r < RPT; r++) {
            if (r0 + r < N) {
#if HAS_SHARED
                out[size_t(z) * N + r0 + r] = T(float(T(sum[r])) + float(T(g_sh * shared[size_t(z) * N + r0 + r])));
#else
                out[size_t(z) * N + r0 + r] = T(sum[r]);
#endif
            }
        }
    }
} else {
    float sum[RPT] = {0};
    for (uint e_i = 0; e_i < K_EXP; e_i++) {
        const device T *xe = x + (size_t(z) * K_EXP + e_i) * K;
        const device uint8_t *we = w + size_t(ids[size_t(z) * K_EXP + e_i]) * N * ROWB;
        const T wt = wts[size_t(z) * K_EXP + e_i];
        float acc[RPT] = {0};
        for (uint i = lid; i < RPT * nu; i += threads_per_simdgroup) {
            const uint r = i / nu;
            const uint u = i % nu;
            if (r0 + r >= N) break;
            GgDot<T, 1, K> o = {xe + u * UNIT, {0}};
            DEQ_AT(we, r0 + r, u / UPB, u % UPB, o);
            acc[r] += o.acc[0].x + o.acc[0].y + o.acc[0].z + o.acc[0].w;
        }
        for (uint r = 0; r < RPT; r++) {
            const float s = simd_sum(acc[r]);
            if (lid == 0 && r0 + r < N) sum[r] += float(T(T(s) * wt));
        }
    }
    if (lid == 0) {
        for (uint r = 0; r < RPT; r++) {
            if (r0 + r < N) {
#if HAS_SHARED
                out[size_t(z) * N + r0 + r] = T(float(T(sum[r])) + float(T(g_sh * shared[size_t(z) * N + r0 + r])));
#else
                out[size_t(z) * N + r0 + r] = T(sum[r]);
#endif
            }
        }
    }
}
