// The generic gather's matvec over a gate and an up bank at once, then SwiGLU on the pair: each projection rounds
// to T as its own gather writes it, then MLX's chain (kernels/mlp/swiglu): g * sigmoid(g) * v, `sigtab` MLX's
// sigmoid of every 16-bit pattern of T. One (token, expert) pair per z; RPT rows per warp.
const unsigned lid = threadIdx.x;
const unsigned r0 = (blockIdx.y * blockDim.y + threadIdx.y) * RPT;
const unsigned nu = K / UNIT;
const unsigned z = blockIdx.z;
const uint8_t *wg_z = (const uint8_t *)wg + (size_t)ids[z] * N * ROWB;
const uint8_t *wu_z = (const uint8_t *)wu + (size_t)ids[z] * N * ROWB;
const auto *x_z = x + (size_t)(z / XDIV) * K;
float acc[2][RPT];
#pragma unroll
for (unsigned r = 0; r < RPT; r++) acc[0][r] = acc[1][r] = 0.0f;
for (unsigned i = lid; i < RPT * nu; i += 32) {
    const unsigned r = i / nu;
    const unsigned u = i % nu;
    if (r0 + r >= N) break;
    GgDot<T, 1, K> g(x_z + u * UNIT);
    DEQ_AT(wg_z, r0 + r, u / UPB, u % UPB, g);
    acc[0][r] += g.acc[0].x + g.acc[0].y + g.acc[0].z + g.acc[0].w;
    GgDot<T, 1, K> v(x_z + u * UNIT);
    DEQ_AT(wu_z, r0 + r, u / UPB, u % UPB, v);
    acc[1][r] += v.acc[0].x + v.acc[0].y + v.acc[0].z + v.acc[0].w;
}
#pragma unroll
for (unsigned r = 0; r < RPT; r++) {
    const T g = (T)gg_warp_sum(acc[0][r]);
    const T v = (T)gg_warp_sum(acc[1][r]);
    if (lid == 0 && r0 + r < N) {
        unsigned short bits;
        memcpy(&bits, &g, 2);
        const T act = (T)((float)g * (float)sigtab[bits]);
        out[(size_t)z * N + r0 + r] = (T)((float)act * (float)v);
    }
}
