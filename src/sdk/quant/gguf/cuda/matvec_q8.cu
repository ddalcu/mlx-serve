// Reads the bank through GG_W and the activations through GG_X, so the MoE decode gather runs
// this same body with the bank offset by the pair's expert.
// Decode and verify for a split-layout Q8_0 weight: a lane takes its unit's 32 bytes in two 16-byte
// loads and dots them against ALL M activation rows, so 2-8 rows (spec verify, small batches) stream
// the same weight bytes as one row instead of M times — the generic kernel's M>1 path held each
// row's activations per lane and ran at ~20 GB/s against 400+ here.
// Split Q8_0 row: nu payloads of 32 B, then nu fp16 scales. Instance z takes rows [z*M, z*M + M).
const unsigned lid = threadIdx.x;
const unsigned r0 = (blockIdx.y * blockDim.y + threadIdx.y) * RPT;
const unsigned nu = K / 32;
const unsigned z = blockIdx.z;

float acc[RPT][M];
#pragma unroll
for (unsigned r = 0; r < RPT; r++)
#pragma unroll
    for (unsigned m = 0; m < M; m++) acc[r][m] = 0.0f;

for (unsigned u = lid; u < nu; u += 32) {
    // At one row the unit's activations are worth staging (they serve every row below); past that
    // M * 32 floats per lane costs more occupancy than the L1 hits it saves.
    float xv[M == 1 ? 32 : 1];
    if constexpr (M == 1) {
        const T *xp = GG_X + u * 32;
#pragma unroll
        for (unsigned j = 0; j < 32; j++) xv[j] = (float)xp[j];
    }

#pragma unroll
    for (unsigned r = 0; r < RPT; r++) {
        const unsigned row = r0 + r;
        if (row >= N) break;
        const uint8_t *base = GG_W + (size_t)row * ROWB;
        const int4 q = *(const int4 *)(base + u * 32);
        const int4 q2 = *(const int4 *)(base + u * 32 + 16);
        const float d = gg_half(base + (size_t)nu * 32 + u * 2, 0);
        const signed char *b0 = (const signed char *)&q;
        const signed char *b1 = (const signed char *)&q2;
#pragma unroll
        for (unsigned m = 0; m < M; m++) {
            float sum = 0.0f;
            if constexpr (M == 1) {
#pragma unroll
                for (unsigned j = 0; j < 16; j++) sum += (float)b0[j] * xv[j];
#pragma unroll
                for (unsigned j = 0; j < 16; j++) sum += (float)b1[j] * xv[16 + j];
            } else {
                const T *xp = GG_X + (size_t)m * K + u * 32;
#pragma unroll
                for (unsigned j = 0; j < 16; j++) sum += (float)b0[j] * (float)xp[j];
#pragma unroll
                for (unsigned j = 0; j < 16; j++) sum += (float)b1[j] * (float)xp[16 + j];
            }
            acc[r][m] += d * sum;
        }
    }
}

#pragma unroll
for (unsigned r = 0; r < RPT; r++) {
#pragma unroll
    for (unsigned m = 0; m < M; m++) {
        const float total = gg_warp_sum(acc[r][m]);
        if (lid == 0 && r0 + r < N) out[(size_t)(z * M + m) * N + r0 + r] = (T)total;
    }
}
