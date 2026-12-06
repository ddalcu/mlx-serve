// Reads the bank through GG_W and the activations through GG_X, so the MoE decode gather runs
// this same body with the bank offset by the pair's expert.
// Decode and verify for an IQ4_XS weight, dotting one weight read against ALL M activation rows.
// 136-byte blocks of 256 weights = d, 2 bytes of high scale bits, 4 bytes of low scale nibbles, then
// 128 bytes of codebook nibbles. A unit is 32 weights = 16 bytes whose base is 8-byte aligned at
// worst, so it loads as four words. Low nibble of byte j is weight j, high nibble is weight 16+j
// (`deq_iq4_xs` -> `gg_iq4_nibbles`). Instance z takes rows [z*M, z*M + M).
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
    float xv[M == 1 ? 32 : 1];
    if constexpr (M == 1) {
        const T *xp = GG_X + u * 32;
#pragma unroll
        for (unsigned j = 0; j < 32; j++) xv[j] = (float)xp[j];
    }
    const unsigned blk = u / 8, ib = u % 8;

#pragma unroll
    for (unsigned r = 0; r < RPT; r++) {
        const unsigned row = r0 + r;
        if (row >= N) break;
        const uint8_t *b = GG_W + (size_t)row * ROWB + (size_t)blk * 136;
        const unsigned scales_h = (unsigned)b[2] | ((unsigned)b[3] << 8);
        const unsigned ls = (((unsigned)b[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) | (((scales_h >> (2 * ib)) & 3) << 4);
        const float d = gg_half(b, 0) * (float)((int)ls - 32);
        const uint8_t *qs = b + 8 + 16 * ib;
        unsigned qw[4];
#pragma unroll
        for (unsigned c = 0; c < 4; c++) qw[c] = *(const unsigned *)(qs + 4 * c);
#pragma unroll
        for (unsigned m = 0; m < M; m++) {
            float sum = 0.0f;
#pragma unroll
            for (unsigned c = 0; c < 4; c++) {
#pragma unroll
                for (unsigned t = 0; t < 4; t++) {
                    const unsigned qb = (qw[c] >> (8 * t)) & 0xFF;
                    const unsigned j = 4 * c + t;
                    if constexpr (M == 1) {
                        sum += (float)kvalues_iq4nl[qb & 0xF] * xv[j];
                        sum += (float)kvalues_iq4nl[qb >> 4] * xv[16 + j];
                    } else {
                        const T *xp = GG_X + (size_t)m * K + u * 32;
                        sum += (float)kvalues_iq4nl[qb & 0xF] * (float)xp[j];
                        sum += (float)kvalues_iq4nl[qb >> 4] * (float)xp[16 + j];
                    }
                }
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
