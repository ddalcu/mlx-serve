// Helpers of the CUDA GDN prework and norm-gate kernels: they round to T after every op, as the composed MLX chain
// does, so the fused kernels stay element for element with it.
template <typename T>
__device__ inline float gdn_r(float x) { return (float)(T)x; }

// MLX CUDA's unary Sigmoid (unary_ops.cuh) on a 16-bit type: its exp is the half-precision `hexp`, each op rounded to T.
template <typename T>
__device__ inline float gdn_sigmoid(float v) {
    const float e = (float)hexp((T)fabsf(v));
    const float sy = gdn_r<T>(1.0f / gdn_r<T>(1.0f + e));
    return v < 0.0f ? sy : gdn_r<T>(1.0f - sy);
}

__device__ inline float gdn_warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ inline float gdn_log1p(float x) {
    const float xp1 = 1.0f + x;
    if (xp1 == 3.402823466e38f) return 3.402823466e38f;
    if (xp1 == 1.0f) return x;
    return x * (logf(xp1) / (xp1 - 1.0f));
}
