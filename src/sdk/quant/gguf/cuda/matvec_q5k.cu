// Reads the bank through GG_W and the activations through GG_X, so the MoE decode gather runs
// this same body with the bank offset by the pair's expert.
// Decode for a RAW q5_k weight: q4_k plus a high-bit plane. 176-byte blocks of 256 weights = d, dmin,
// 12 bytes of 6-bit scale/min pairs, 32 bytes of qh at +16, then 128 bytes of nibbles at +48. A unit
// is 64 weights; bit 2j of qh byte i is weight i's fifth bit, bit 2j+1 is weight 32+i's
// (`deq_q45_k` with five). Raw is 5.5 bits/weight against affine 5-bit's 6.
const unsigned lid = threadIdx.x;
const unsigned r0 = (blockIdx.y * blockDim.y + threadIdx.y) * RPT;
const unsigned nu = K / 64;
const unsigned z = blockIdx.z;
constexpr unsigned G = gg_row_groups(K / 64, RPT);
constexpr unsigned LPR = 32 / G;
const unsigned g = lid / LPR, sub = lid % LPR;

float acc[RPT / G];
#pragma unroll
for (unsigned r = 0; r < RPT / G; r++) acc[r] = 0.0f;

for (unsigned u = sub; u < nu; u += LPR) {
    const T *xp = GG_X + (size_t)u * 64;
    float xlo[32], xhi[32];
    float sx_lo = 0.0f, sx_hi = 0.0f;
#pragma unroll
    for (unsigned i = 0; i < 32; i++) {
        xlo[i] = (float)xp[i];
        xhi[i] = (float)xp[32 + i];
        sx_lo += xlo[i];
        sx_hi += xhi[i];
    }
    const unsigned blk = u / 4, j = u % 4;

#pragma unroll
    for (unsigned r = 0; r < RPT / G; r++) {
        const unsigned row = r0 + g + G * r;
        if (row >= N) break;
        const uint8_t *b = GG_W + (size_t)row * ROWB + (size_t)blk * 176;
        const float d = gg_half(b, 0), dmin = gg_half(b, 2);
        float s0, m0, s1, m1;
        gg_scale_min_k4(2 * j, b + 4, s0, m0);
        gg_scale_min_k4(2 * j + 1, b + 4, s1, m1);
        float lo = 0.0f, hi = 0.0f;
#pragma unroll
        for (unsigned c = 0; c < 8; c++) {
            const unsigned qw = *(const unsigned *)(b + 48 + 32 * j + 4 * c);
            const unsigned hw = *(const unsigned *)(b + 16 + 4 * c);
#pragma unroll
            for (unsigned t = 0; t < 4; t++) {
                const unsigned qb = (qw >> (8 * t)) & 0xFF;
                const unsigned hb = ((hw >> (8 * t)) & 0xFF) >> (2 * j);
                lo += (float)((qb & 0xF) | ((hb & 1) << 4)) * xlo[4 * c + t];
                hi += (float)((qb >> 4) | (((hb >> 1) & 1) << 4)) * xhi[4 * c + t];
            }
        }
        acc[r] += d * (s0 * lo + s1 * hi) - dmin * (m0 * sx_lo + m1 * sx_hi);
    }
}

#pragma unroll
for (unsigned r = 0; r < RPT / G; r++) {
    const float total = gg_group_sum(acc[r], LPR);
    if (sub == 0 && r0 + g + G * r < N) out[(size_t)z * N + r0 + g + G * r] = (T)total;
}
