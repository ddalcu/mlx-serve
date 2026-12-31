// Fused exact trunk lm_head rescore + exact top-K + DFlash2 selector edge dot + greedy path trace.
// 1 threadgroup of K * 32 threads (K simdgroups of 32 lanes, K <= 32, RK <= 32):
//   1. Rescore all RK coarse candidates through the trunk lm_head:
//      BITS == 0 rescores dense `[V, H]` `lm_w` in `T` (`lm_s`/`lm_b` are unused dummies);
//      BITS > 0 rescores affine quantized `lm_w`/`lm_s`/`lm_b` (arbitrary BITS, GS).
//   2. Select the exact top-K distinct candidates by trunk unary logit (NaNs lose to finite values;
//      ties break to the lowest candidate slot; all-NaN falls back to lowest unused slot).
//   3. Compute exact selector edge dot product against the single chosen previous token only.
//   4. Emit greedy token id for each block position t = 0..M-1 (NaNs lose; ties break to lowest slot).
uint sg = simdgroup_index_in_threadgroup;
uint lane = thread_index_in_simdgroup;
threadgroup float sh_unary[32];
threadgroup float sh_scores[32];
threadgroup int sh_top[32];
threadgroup float sh_top_u[32];
threadgroup int shared_prev;

for (uint t = 0; t < M; ++t) {
    const device T* xt = x + (size_t)t * H;
    for (uint cj = sg; cj < RK; cj += K) {
        int cand = cands[t * RK + cj];
        float u_acc = 0.0f;
        if constexpr (BITS == 0) {
            const device T* lw = reinterpret_cast<const device T*>(lm_w) + (size_t)cand * H;
            const uint h4 = H & ~3u;
            for (uint col = lane * 4; col < h4; col += 128) {
                u_acc = fma(float(xt[col + 0]), float(lw[col + 0]), u_acc);
                u_acc = fma(float(xt[col + 1]), float(lw[col + 1]), u_acc);
                u_acc = fma(float(xt[col + 2]), float(lw[col + 2]), u_acc);
                u_acc = fma(float(xt[col + 3]), float(lw[col + 3]), u_acc);
            }
            for (uint col = h4 + lane; col < H; col += 32) {
                u_acc = fma(float(xt[col]), float(lw[col]), u_acc);
            }
        } else {
            constexpr uint W_WORDS = (H * BITS) / 32;
            constexpr uint N_GRP = H / GS;
            constexpr uint MASK = (1u << BITS) - 1u;
            const device uint* lw = reinterpret_cast<const device uint*>(lm_w) + (size_t)cand * W_WORDS;
            const device T* ls = lm_s + (size_t)cand * N_GRP;
            const device T* lb = lm_b + (size_t)cand * N_GRP;
            for (uint g = lane; g < N_GRP; g += 32) {
                float sc = float(ls[g]);
                float bi = float(lb[g]);
                uint base_col = g * GS;
                float g_dot = 0.0f;
                float g_xsum = 0.0f;
                for (uint i = 0; i < GS; ++i) {
                    uint col = base_col + i;
                    uint bit = col * BITS;
                    uint wi = bit >> 5;
                    uint off = bit & 31u;
                    uint w0 = lw[wi];
                    uint q = (off + BITS <= 32 ? (w0 >> off) : ((w0 >> off) | (lw[wi + 1] << (32 - off)))) & MASK;
                    float xv = float(xt[col]);
                    g_dot += xv * float(q);
                    g_xsum += xv;
                }
                u_acc += sc * g_dot + bi * g_xsum;
            }
        }
        float u = simd_sum(u_acc);
        if (lane == 0) sh_unary[cj] = u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0 && lane == 0) {
        uint used = 0;
        for (uint out_i = 0; out_i < K; ++out_i) {
            uint bi = 0;
            bool has_unused = false;
            bool has_valid = false;
            float bv = -INFINITY;
            for (uint j = 0; j < RK; ++j) {
                if (((used >> j) & 1u) != 0) continue;
                if (!has_unused) {
                    bi = j;
                    has_unused = true;
                }
                float v = sh_unary[j];
                if (!isnan(v) && (!has_valid || v > bv)) {
                    bv = v;
                    bi = j;
                    has_valid = true;
                }
            }
            used |= (1u << bi);
            sh_top[out_i] = cands[t * RK + bi];
            sh_top_u[out_i] = has_valid ? bv : -INFINITY;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < K) {
        int cand = sh_top[sg];
        int prev = (t == 0) ? anchor[0] : shared_prev;
        const device T* pc = pred_cb + (size_t)prev * RANK;
        const device T* scb = succ_cb + (size_t)cand * RANK;
        const device T* hpt = hp + (size_t)t * RANK;
        float e_acc = 0.0f;
        for (uint d = lane; d < RANK; d += 32) {
            e_acc += float(pc[d]) * float(hpt[d]) * float(scb[d]);
        }
        float edge = simd_sum(e_acc);
        if (lane == 0) sh_scores[sg] = sh_top_u[sg] + edge;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0 && lane == 0) {
        uint win = 0;
        bool has_valid = false;
        float best = -INFINITY;
        for (uint j = 0; j < K; ++j) {
            float v = sh_scores[j];
            if (!isnan(v) && (!has_valid || v > best)) {
                best = v;
                win = j;
                has_valid = true;
            }
        }
        int tok = sh_top[win];
        out_ids[t] = tok;
        shared_prev = tok;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
