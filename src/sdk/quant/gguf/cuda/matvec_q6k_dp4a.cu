// q6_k against q8_1 activations with `__dp4a`, llama.cpp's `vec_dot_q6_K_q8_1_impl_mmvq`: a 6-bit
// weight is the ql nibble plus two qh bits, centred by `__vsubss4(v, 0x20202020)` (q - 32 per byte),
// dotted against the activation and scaled by the group's int8 scale, all times d.
// LOSSY in the activation (gated by `MLX_SERVE_GGUF_INT8_ACT`). Split row: nb payloads of 192 B
// (ql 128 then qh 64) and nb heads of 18 B. A unit is 128 weights = four q8_1 blocks: the low
// nibbles cover weights 0..63 (blocks 0,1) and the high nibbles 64..127 (blocks 2,3).
const unsigned lid = threadIdx.x;
const unsigned r0 = (blockIdx.y * blockDim.y + threadIdx.y) * RPT;
const unsigned nu = K / 128;
const unsigned nb = K / 256;
const unsigned z = blockIdx.z;

float acc[RPT][M];
#pragma unroll
for (unsigned r = 0; r < RPT; r++)
#pragma unroll
    for (unsigned m = 0; m < M; m++) acc[r][m] = 0.0f;

for (unsigned u = lid; u < nu; u += 32) {
    const unsigned blk = u / 2, n = u % 2;
#pragma unroll
    for (unsigned r = 0; r < RPT; r++) {
        const unsigned row = r0 + r;
        if (row >= N) break;
        const uint8_t *base = w + (size_t)row * ROWB;
        const uint8_t *qs = base + (size_t)blk * 192;
        const uint8_t *hd = base + (size_t)nb * 192 + (size_t)blk * 18;
        const uint8_t *ql = qs + 64 * n;
        const uint8_t *qh = qs + 128 + 32 * n;
        const signed char *sc = (const signed char *)(hd + 8 * n);
        const float d = gg_half(hd, 16);
#pragma unroll
        for (unsigned m = 0; m < M; m++) {
            const uint8_t *xbase = xq + ((size_t)m * (K / 32) + (size_t)u * 4) * 36;
            float sumf = 0.0f;
#pragma unroll
            for (unsigned p = 0; p < 2; p++) {
#pragma unroll
                for (unsigned half = 0; half < 2; half++) {
                    // Which q8_1 block these 32 weights live in, and its scale.
                    const uint8_t *xa = xbase + (size_t)(half * 2 + p) * 36;
                    const float d8 = __half2float(__ushort_as_half((unsigned short)(xa[0] | (xa[1] << 8))));
                    const int *uu = (const int *)(xa + 4);
#pragma unroll
                    for (unsigned g = 0; g < 2; g++) {
                        const int scale = (int)sc[g + 2 * p + 4 * half];
                        int dot = 0;
#pragma unroll
                        for (unsigned k = 0; k < 4; k++) {
                            const unsigned c = 4 * g + k;
                            const unsigned vl = *(const unsigned *)(ql + 32 * p + 4 * c);
                            const unsigned vh = *(const unsigned *)(qh + 4 * c);
                            const int vil = (int)((half == 0 ? vl : (vl >> 4)) & 0x0F0F0F0Fu);
                            const int vih = (int)((((half == 0 ? vh : (vh >> 4)) >> (2 * p)) << 4) & 0x30303030u);
                            const int vi = __vsubss4(vil | vih, 0x20202020);
                            dot = __dp4a(vi, uu[c], dot);
                        }
                        sumf += d8 * (float)dot * (float)scale;
                    }
                }
            }
            acc[r][m] += d * sumf;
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
