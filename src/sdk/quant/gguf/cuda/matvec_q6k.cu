// Reads the bank through GG_W and the activations through GG_X, so the MoE decode gather runs
// this same body with the bank offset by the pair's expert.
// Decode for a split-layout q6_k weight. Split row: nb payloads of 192 B (ql 128 then qh 64) and nb
// heads of 18 B (8 scales per unit, then d at +16). A unit is 128 weights; the payload is 16-byte
// aligned so its 4-byte groups load as words, and `value = dl*(q - 32)` factors the -32 out of the
// dot product into dl*32*sum(x) per scale group, as `deq_q6_k_split` spells the rest.
const unsigned lid = threadIdx.x;
const unsigned r0 = (blockIdx.y * blockDim.y + threadIdx.y) * RPT;
const unsigned nu = K / 128;
const unsigned nb = K / 256;
const unsigned z = blockIdx.z;
constexpr unsigned G = gg_row_groups(K / 128, RPT);
constexpr unsigned LPR = 32 / G;
const unsigned g = lid / LPR, sub = lid % LPR;

float acc[RPT / G];
#pragma unroll
for (unsigned r = 0; r < RPT / G; r++) acc[r] = 0.0f;

for (unsigned u = sub; u < nu; u += LPR) {
    const unsigned blk = u / 2, n = u % 2;
    const T *xp = GG_X + (size_t)u * 128;
#pragma unroll
    for (unsigned r = 0; r < RPT / G; r++) {
        const unsigned row = r0 + g + G * r;
        if (row >= N) break;
        const uint8_t *base = GG_W + (size_t)row * ROWB;
        const uint8_t *qs = base + (size_t)blk * 192;
        const uint8_t *hd = base + (size_t)nb * 192 + (size_t)blk * 18;
        const uint8_t *ql = qs + 64 * n;
        const uint8_t *qh = qs + 128 + 32 * n;
        const uint8_t *sc = hd + 8 * n;
        const float d = gg_half(hd, 16);
        float sum = 0.0f;
#pragma unroll
        for (unsigned p = 0; p < 2; p++) {
#pragma unroll
            for (unsigned g = 0; g < 2; g++) {
                const float dlo = d * (float)(int8_t)sc[g + 2 * p];
                const float dhi = d * (float)(int8_t)sc[g + 2 * p + 4];
                float lo = 0.0f, hi = 0.0f, sxlo = 0.0f, sxhi = 0.0f;
                const uint4 qv4 = *(const uint4 *)(ql + 32 * p + 16 * g);
                const uint4 hv4 = *(const uint4 *)(qh + 16 * g);
                const unsigned *qv = (const unsigned *)&qv4;
                const unsigned *hv = (const unsigned *)&hv4;
                float xv1[16], xv2[16];
                gg_ldx8(xp + 32 * p + 16 * g, xv1);
                gg_ldx8(xp + 32 * p + 16 * g + 8, xv1 + 8);
                gg_ldx8(xp + 32 * p + 64 + 16 * g, xv2);
                gg_ldx8(xp + 32 * p + 64 + 16 * g + 8, xv2 + 8);
#pragma unroll
                for (unsigned c = 4 * g; c < 4 * g + 4; c++) {
                    const unsigned qw = qv[c - 4 * g];
                    const unsigned hw = hv[c - 4 * g];
#pragma unroll
                    for (unsigned t = 0; t < 4; t++) {
                        const unsigned qb = (qw >> (8 * t)) & 0xFF;
                        const unsigned hb = ((hw >> (8 * t)) & 0xFF) >> (2 * p);
                        const float x1 = xv1[4 * (c - 4 * g) + t];
                        const float x2 = xv2[4 * (c - 4 * g) + t];
                        lo += (float)((qb & 0xF) | ((hb & 3) << 4)) * x1;
                        hi += (float)((qb >> 4) | (((hb >> 4) & 3) << 4)) * x2;
                        sxlo += x1;
                        sxhi += x2;
                    }
                }
                sum += dlo * (lo - 32.0f * sxlo) + dhi * (hi - 32.0f * sxhi);
            }
        }
        acc[r] += sum;
    }
}

#pragma unroll
for (unsigned r = 0; r < RPT / G; r++) {
    const float total = gg_group_sum(acc[r], LPR);
    if (sub == 0 && r0 + g + G * r < N) out[(size_t)z * N + r0 + g + G * r] = (T)total;
}
