// IQ4_NL against q8_1 activations with `__dp4a`, llama.cpp's `vec_dot_iq4_nl_q8_1`: the codebook
// lookup is `gg_table16` (their __byte_perm trick), giving the low nibbles' values packed for
// weights j..j+3 and the high nibbles' for weights 16+j.., then one dot and d_w * d_x * sum.
// LOSSY in the activation (gated by `MLX_SERVE_GGUF_INT8_ACT`). Split row: nu payloads of 16 B then
// nu fp16 scales; a unit is 32 weights = one q8_1 block.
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
#pragma unroll
    for (unsigned r = 0; r < RPT; r++) {
        const unsigned row = r0 + r;
        if (row >= N) break;
        const uint8_t *base = w + (size_t)row * ROWB;
        const uint8_t *qs = base + u * 16;
        const float d = gg_half(base + (size_t)nu * 16 + u * 2, 0);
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
