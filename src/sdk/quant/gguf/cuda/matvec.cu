// y = x w^T straight off the blocks, one warp per RPT weight rows, lanes striding the row's units.
// The CUDA twin of metal/kernels/matvec_body.metal: same decode-once-per-unit shape, warp reduction
// instead of simd_sum. Instance z takes activation rows [z * M, z * M + M).
const unsigned lid = threadIdx.x;
const unsigned r0 = (blockIdx.y * blockDim.y + threadIdx.y) * RPT;
const unsigned nu = K / UNIT;
const unsigned z = blockIdx.z;
float acc[RPT][M];
#pragma unroll
for (unsigned r = 0; r < RPT; r++)
#pragma unroll
    for (unsigned m = 0; m < M; m++) acc[r][m] = 0.0f;

for (unsigned i = lid; i < RPT * nu; i += 32) {
    const unsigned r = i / nu;
    const unsigned u = i % nu;
    if (r0 + r >= N) break;
    GgDot<T, M, K> o(GG_X + u * UNIT);
    DEQ_AT(GG_W, r0 + r, u / UPB, u % UPB, o);
#pragma unroll
    for (unsigned m = 0; m < M; m++) acc[r][m] += o.acc[m].x + o.acc[m].y + o.acc[m].z + o.acc[m].w;
}

#pragma unroll
for (unsigned r = 0; r < RPT; r++) {
#pragma unroll
    for (unsigned m = 0; m < M; m++) {
        const float total = gg_warp_sum(acc[r][m]);
        if (lid == 0 && r0 + r < N) out[(size_t)(z * M + m) * N + r0 + r] = (T)total;
    }
}
