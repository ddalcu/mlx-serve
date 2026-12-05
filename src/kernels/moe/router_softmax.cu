// CUDA twin of router.fmt.metal's softmax and softmax_gate modes: top-K by softmax probability with the lowest-index
// tie-break, the K probabilities summed in ascending order in TOUT and divided out, and (GATE) the shared-expert
// gate's dot on the warps that sit out the selection. One block of TG threads a row; grid y = row.
const unsigned row = blockIdx.y;
const unsigned tid = threadIdx.x;
const unsigned lane = tid & 31;
__shared__ float rk[NE];
__shared__ unsigned sel[NK];
__shared__ float gp[TG / 32];
const size_t rbase = (size_t)row * NE;
for (unsigned e = tid; e < NE; e += TG) rk[e] = (float)logits[rbase + e];
__syncthreads();
if (GATE && tid >= 32) {
    float ga = 0.0f;
    for (unsigned k = tid - 32; k < (unsigned)GK; k += TG - 32) ga += (float)gx[(size_t)row * GK + k] * (float)gw[k];
    for (int o = 16; o > 0; o >>= 1) ga += __shfl_xor_sync(0xffffffffu, ga, o);
    if (lane == 0) gp[tid / 32] = ga;
}
if (tid < 32) {
    constexpr unsigned EPL = (NE + 31) / 32;
    float mine[EPL];
    for (unsigned i = 0; i < EPL; ++i) {
        const unsigned e = lane + 32 * i;
        mine[i] = (e < NE) ? rk[e] : -INFINITY;
    }
    for (unsigned r = 0; r < NK; ++r) {
        float best = -INFINITY;
        unsigned bslot = 0xFFFFFFFFu;
        for (unsigned i = 0; i < EPL; ++i) {
            if (mine[i] > best) { best = mine[i]; bslot = i; }
        }
        float gmax = best;
        for (int o = 16; o > 0; o >>= 1) gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, o));
        unsigned cand = (best == gmax) ? lane + 32 * bslot : 0xFFFFFFFFu;
        for (int o = 16; o > 0; o >>= 1) cand = min(cand, __shfl_xor_sync(0xffffffffu, cand, o));
        const unsigned gidx = min(cand, (unsigned)(NE - 1));
        if (gidx % 32 == lane) mine[gidx / 32] = -INFINITY;
        if (lane == 0) sel[r] = gidx;
    }
    __syncwarp();
    // MLX's softmax_single_row reduction tree: ceil(NE/4) virtual threads summing four consecutive values.
    constexpr int VT = (NE + 3) / 4;
    constexpr int SIMDS = (VT + 31) / 32;
    float lane_max = -INFINITY;
    for (int g = 0; g < SIMDS; ++g) {
        const int vt = g * 32 + (int)lane;
        float m = -INFINITY;
        for (int i = 0; i < 4; ++i) {
            const int e = vt * 4 + i;
            if (e < NE) m = fmaxf(m, rk[e]);
        }
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if ((int)lane == g) lane_max = m;
    }
    float smax = lane_max;
    for (int o = 16; o > 0; o >>= 1) smax = fmaxf(smax, __shfl_xor_sync(0xffffffffu, smax, o));
    float lane_sum = 0.0f;
    for (int g = 0; g < SIMDS; ++g) {
        const int vt = g * 32 + (int)lane;
        float acc = 0.0f;
        for (int i = 0; i < 4; ++i) {
            const int e = vt * 4 + i;
            acc += (e < NE) ? expf(rk[e] - smax) : 0.0f;
        }
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
        if ((int)lane == g) lane_sum = acc;
    }
    float tsum = lane_sum;
    for (int o = 16; o > 0; o >>= 1) tsum += __shfl_xor_sync(0xffffffffu, tsum, o);
    const float snorm = 1.0f / tsum;

    float w = 0.0f;
    unsigned myidx = 0;
    if (lane < NK) {
        myidx = sel[lane];
        w = (float)(TOUT)(expf((float)logits[rbase + myidx] - smax) * snorm);
    }
    float tot = 0.0f;
    for (int j = 0; j < NK; ++j) tot = (float)(TOUT)(__shfl_sync(0xffffffffu, w, j) + tot);
    w = w / (float)(TOUT)tot;
    if (lane < NK) {
        inds[(size_t)row * NK + lane] = myidx;
        scores[(size_t)row * NK + lane] = (TOUT)w;
    }
}
if (GATE) {
    __syncthreads();
    if (tid == 0) {
        float gt = 0.0f;
        for (unsigned g = 1; g < TG / 32; ++g) gt += gp[g];
        glogit[row] = (TOUT)gt;
    }
}
