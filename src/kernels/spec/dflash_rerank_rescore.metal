// Parallel M-threadgroup exact trunk lm_head rescore + exact top-K selection.
// Grid: (min(K, 16) * 32, M, 1), Threadgroup: (min(K, 16) * 32, 1, 1) — one TG per draft position t = 0..M-1.
// BITS == 0 rescores dense `[V, H]` `lm_w` in `T` (`lm_s`/`lm_b` are unused dummies);
// BITS > 0 rescores affine-quantized `lm_w`/`lm_s`/`lm_b`.
uint t = threadgroup_position_in_grid.y;
uint sg = simdgroup_index_in_threadgroup;
uint lane = thread_index_in_simdgroup;
constexpr uint NSG = (K < 16u) ? K : 16u;
threadgroup float sh_unary[32];

const device T* xt = x + (size_t)t * H;
for (uint cj = sg; cj < RK; cj += NSG) {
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
        top_ids[t * K + out_i] = cands[t * RK + bi];
        top_unary[t * K + out_i] = has_valid ? bv : -INFINITY;
    }
}
