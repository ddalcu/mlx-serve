// Decode for a RAW q4_k weight — no transcode to MLX affine, which would make the weight 11% bigger
// (20 bytes per 32 weights against 144 per 256) on a bandwidth-bound path.
// Layout: 144-byte blocks of 256 weights = d (fp16), dmin (fp16), 12 bytes of 6-bit scale/min pairs,
// then 128 bytes of nibbles. A unit is 64 weights = 32 contiguous bytes, 16-byte aligned, so a lane
// takes it in two 16-byte loads. Low nibble of byte i is weight i (sub-block 2j), high nibble is
// weight 32+i (sub-block 2j+1), matching `deq_q45_k`.
// Reads the bank through GG_W and the activations through GG_X, so the MoE decode gather runs this
// same body with the bank offset by the pair's expert.
// value = d*sc*q - dmin*mn, so the subtraction factors out of the dot product: it is dmin*mn*sum(x)
// over the sub-block, one multiply instead of 32.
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
    // A 64-weight unit would need 64 staged floats per lane, ~80 registers with the accumulators,
    // and the occupancy that costs is worth more than the reuse: x is K*2 bytes and L1-resident, so
    // the rows re-read it cheaply. Only the two sub-block sums of x are kept, being row-independent.
    float sx_lo = 0.0f, sx_hi = 0.0f;
#pragma unroll
    for (unsigned c = 0; c < 4; c++) {
        float xl[8], xh[8];
        gg_ldx8(xp + 8 * c, xl);
        gg_ldx8(xp + 32 + 8 * c, xh);
#pragma unroll
        for (unsigned i = 0; i < 8; i++) {
            sx_lo += xl[i];
            sx_hi += xh[i];
        }
    }
    const unsigned blk = u / 4, j = u % 4;

#pragma unroll
    for (unsigned r = 0; r < RPT / G; r++) {
        const unsigned row = r0 + g + G * r;
        if (row >= N) break;
        const uint8_t *b = GG_W + (size_t)row * ROWB + (size_t)blk * 144;
        const float d = gg_half(b, 0), dmin = gg_half(b, 2);
        float s0, m0, s1, m1;
        gg_scale_min_k4(2 * j, b + 4, s0, m0);
        gg_scale_min_k4(2 * j + 1, b + 4, s1, m1);
        const int4 w0 = *(const int4 *)(b + 16 + 32 * j);
        const int4 w1 = *(const int4 *)(b + 16 + 32 * j + 16);
        const uint8_t *q = (const uint8_t *)&w0;
        const uint8_t *q2 = (const uint8_t *)&w1;
        float lo = 0.0f, hi = 0.0f;
#pragma unroll
        for (unsigned c = 0; c < 2; c++) {
            float xa[8], xb[8], xc[8], xd[8];
            gg_ldx8(xp + 8 * c, xa);
            gg_ldx8(xp + 16 + 8 * c, xb);
            gg_ldx8(xp + 32 + 8 * c, xc);
            gg_ldx8(xp + 48 + 8 * c, xd);
#pragma unroll
            for (unsigned k = 0; k < 8; k++) {
                lo += (float)(q[8 * c + k] & 0xF) * xa[k];
                hi += (float)(q[8 * c + k] >> 4) * xc[k];
                lo += (float)(q2[8 * c + k] & 0xF) * xb[k];
                hi += (float)(q2[8 * c + k] >> 4) * xd[k];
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
