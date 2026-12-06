// IQ4_XS against q8_1 activations with `__dp4a`: the same codebook lookup as IQ4_NL
// (`gg_table16`, llama.cpp's __byte_perm trick) with IQ4_XS's 6-bit per-unit scale.
// LOSSY in the activation (gated by `MLX_SERVE_GGUF_INT8_ACT`). 136-byte blocks of 256 weights:
// d, 2 bytes of high scale bits, 4 bytes of low scale nibbles, 128 bytes of nibbles at +8.
// A unit is 32 weights = 16 bytes = one q8_1 block.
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
    const unsigned blk = u / 8, ib = u % 8;
#pragma unroll
    for (unsigned r = 0; r < RPT; r++) {
        const unsigned row = r0 + r;
        if (row >= N) break;
        const uint8_t *b = w + (size_t)row * ROWB + (size_t)blk * 136;
        const unsigned scales_h = (unsigned)b[2] | ((unsigned)b[3] << 8);
        const unsigned ls = (((unsigned)b[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) | (((scales_h >> (2 * ib)) & 3) << 4);
        const float d = gg_half(b, 0) * (float)((int)ls - 32);
        const uint8_t *qs = b + 8 + 16 * ib;
#pragma unroll
        for (unsigned m = 0; m < M; m++) {
            const uint8_t *xa = xq + ((size_t)m * (K / 32) + u) * 36;
            const float d8 = __half2float(__ushort_as_half((unsigned short)(xa[0] | (xa[1] << 8))));
            const int *uu = (const int *)(xa + 4);
            int sumi = 0;
#pragma unroll
            for (unsigned l = 0; l < 4; l++) {
                const int2 v = gg_table16(*(const int *)(qs + 4 * l), kvalues_iq4nl);
                sumi = __dp4a(v.x, uu[l], sumi);
                sumi = __dp4a(v.y, uu[4 + l], sumi);
            }
            acc[r][m] += d * d8 * (float)sumi;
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
