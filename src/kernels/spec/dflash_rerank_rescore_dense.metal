// Parallel M-threadgroup exact dense trunk lm_head rescore + exact top-K selection.
// Grid: (min(K, 16) * 32, M, 1), Threadgroup: (min(K, 16) * 32, 1, 1) — one TG per draft position t = 0..M-1.
uint t = threadgroup_position_in_grid.y;
uint sg = simdgroup_index_in_threadgroup;
uint lane = thread_index_in_simdgroup;
constexpr uint NSG = (K < 16u) ? K : 16u;
threadgroup float sh_unary[32];

const device T* xt = x + (size_t)t * H;
for (uint cj = sg; cj < RK; cj += NSG) {
    int cand = cands[t * RK + cj];
    const device T* lw = lm_w + (size_t)cand * H;
    float u_acc = 0.0f;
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
