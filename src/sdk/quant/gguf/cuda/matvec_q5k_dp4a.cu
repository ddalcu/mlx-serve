// q5_k against q8_1 activations with `__dp4a`, llama.cpp's `vec_dot_q5_K_q8_1_impl_vmmq`: the fifth
// bit joins the nibble as `((vh >> i) << 4) & 0x10101010`, then the same dot1/dot2 pair as q4_k and
//   d * sum_i(d8_i * dot1_i * sc_i) - dmin * sum_i(d8_i * dot2_i * m_i).
// LOSSY in the activation (gated by `MLX_SERVE_GGUF_INT8_ACT`). 176-byte blocks of 256 weights:
// d, dmin, 12 bytes of scale/min pairs, 32 bytes of qh at +16, 128 bytes of nibbles at +48. A unit is
// 64 weights: low nibbles with qh bit 2j are sub-block 2j, high nibbles with bit 2j+1 are 2j+1.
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
        const uint8_t *b = w + (size_t)row * ROWB + (size_t)blk * 176;
        const float d = gg_half(b, 0), dmin = gg_half(b, 2);
        float s0, m0, s1, m1;
        gg_scale_min_k4(2 * j, b + 4, s0, m0);
        gg_scale_min_k4(2 * j + 1, b + 4, s1, m1);
#pragma unroll
        for (unsigned m = 0; m < M; m++) {
            const uint8_t *xa = xq + ((size_t)m * (K / 32) + (size_t)u * 2) * 36;
            const uint8_t *xb = xa + 36;
            const float d8a = __half2float(__ushort_as_half((unsigned short)(xa[0] | (xa[1] << 8))));
            const float d8b = __half2float(__ushort_as_half((unsigned short)(xb[0] | (xb[1] << 8))));
            int dot_a = 0, sum_a = 0, dot_b = 0, sum_b = 0;
#pragma unroll
            for (unsigned c = 0; c < 8; c++) {
                const unsigned vl = *(const unsigned *)(b + 48 + 32 * j + 4 * c);
                const unsigned vh = *(const unsigned *)(b + 16 + 4 * c);
                const int va = (int)((vl & 0x0F0F0F0Fu) | (((vh >> (2 * j)) << 4) & 0x10101010u));
                const int vb = (int)(((vl >> 4) & 0x0F0F0F0Fu) | (((vh >> (2 * j + 1)) << 4) & 0x10101010u));
                const int ua = *(const int *)(xa + 4 + 4 * c);
                const int ub = *(const int *)(xb + 4 + 4 * c);
                dot_a = __dp4a(va, ua, dot_a);
                sum_a = __dp4a(0x01010101, ua, sum_a);
                dot_b = __dp4a(vb, ub, dot_b);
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
