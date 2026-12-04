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

float acc[RPT];
#pragma unroll
for (unsigned r = 0; r < RPT; r++) acc[r] = 0.0f;

for (unsigned u = lid; u < nu; u += 32) {
    const unsigned blk = u / 2, n = u % 2;
    const T *xp = GG_X + (size_t)u * 128;
#pragma unroll
    for (unsigned r = 0; r < RPT; r++) {
        const unsigned row = r0 + r;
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
#pragma unroll
                for (unsigned c = 4 * g; c < 4 * g + 4; c++) {
                    const unsigned qw = *(const unsigned *)(ql + 32 * p + 4 * c);
                    const unsigned hw = *(const unsigned *)(qh + 4 * c);
#pragma unroll
                    for (unsigned t = 0; t < 4; t++) {
                        const unsigned qb = (qw >> (8 * t)) & 0xFF;
                        const unsigned hb = ((hw >> (8 * t)) & 0xFF) >> (2 * p);
                        const float x1 = (float)xp[4 * (8 * p + c) + t];
                        const float x2 = (float)xp[4 * (8 * p + 16 + c) + t];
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
for (unsigned r = 0; r < RPT; r++) {
    const float total = gg_warp_sum(acc[r]);
    if (lid == 0 && r0 + r < N) out[(size_t)z * N + r0 + r] = (T)total;
}
