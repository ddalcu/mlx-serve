// q4_k against q8_1 activations with `__dp4a`, the same arithmetic as llama.cpp's
// `vec_dot_q4_K_q8_1_impl_vmmq`: per 32-weight sub-block dot1 = sum(q_w * q_x) and
// dot2 = sum(q_x) (dp4a against 0x01010101), then
//   d * sum_i(d8_i * dot1_i * sc_i) - dmin * sum_i(d8_i * dot2_i * m_i).
// A nibble group packs straight into dp4a's operand: (w & 0x0F0F0F0F) IS four int8 weights.
// LOSSY (the activations are int8); gated by `MLX_SERVE_GGUF_INT8_ACT`.
// Weights: 144-byte blocks of 256, a unit is 64 weights whose low nibbles are sub-block 2j and high
// nibbles sub-block 2j+1. Activations: q8_1 blocks of 36 bytes, two per unit.
const unsigned lid = threadIdx.x;
const unsigned r0 = (blockIdx.y * blockDim.y + threadIdx.y) * RPT;
const unsigned nu = K / 64;
const unsigned z = blockIdx.z;

float acc[RPT][M];
#pragma unroll
for (unsigned r = 0; r < RPT; r++)
#pragma unroll
    for (unsigned m = 0; m < M; m++) acc[r][m] = 0.0f;

for (unsigned u = lid; u < nu; u += 32) {
    const unsigned blk = u / 4, j = u % 4;
#pragma unroll
    for (unsigned r = 0; r < RPT; r++) {
        const unsigned row = r0 + r;
        if (row >= N) break;
        const uint8_t *b = w + (size_t)row * ROWB + (size_t)blk * 144;
        const float d = gg_half(b, 0), dmin = gg_half(b, 2);
        float s0, m0, s1, m1;
        gg_scale_min_k4(2 * j, b + 4, s0, m0);
        gg_scale_min_k4(2 * j + 1, b + 4, s1, m1);
        const uint8_t *qs = b + 16 + 32 * j;
#pragma unroll
        for (unsigned m = 0; m < M; m++) {
            // The two q8_1 blocks this unit's halves pair with.
            const uint8_t *xa = xq + ((size_t)m * (K / 32) + (size_t)u * 2) * 36;
            const uint8_t *xb = xa + 36;
            const float d8a = __half2float(__ushort_as_half((unsigned short)(xa[0] | (xa[1] << 8))));
            const float d8b = __half2float(__ushort_as_half((unsigned short)(xb[0] | (xb[1] << 8))));
            int dot_a = 0, sum_a = 0, dot_b = 0, sum_b = 0;
#pragma unroll
            for (unsigned c = 0; c < 8; c++) {
                const unsigned wq = *(const unsigned *)(qs + 4 * c);
                const int ua = *(const int *)(xa + 4 + 4 * c);
                const int ub = *(const int *)(xb + 4 + 4 * c);
                dot_a = __dp4a((int)(wq & 0x0F0F0F0Fu), ua, dot_a);
                sum_a = __dp4a(0x01010101, ua, sum_a);
                dot_b = __dp4a((int)((wq >> 4) & 0x0F0F0F0Fu), ub, dot_b);
                sum_b = __dp4a(0x01010101, ub, sum_b);
            }
            acc[r][m] += d * (d8a * (float)dot_a * s0 + d8b * (float)dot_b * s1) -
                         dmin * (d8a * (float)sum_a * m0 + d8b * (float)sum_b * m1);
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
