// One warp, one head's row: RMS norm by weight nw, rounded to T, then complex-pair RoPE by the row's 64 angles; four columns per lane.
template <typename T>
__device__ __forceinline__ void norm_rope(T* dst, const T* src, const T* nw, const float* cs, const float* sn, float eps) {
  const int lane = threadIdx.x & 31;
  float n[4], ss = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    n[i] = static_cast<float>(src[lane * 4 + i]);
    ss += n[i] * n[i];
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float inv = rsqrtf(ss / 128.0f + eps);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    n[i] = static_cast<float>(static_cast<T>(n[i] * inv * static_cast<float>(nw[lane * 4 + i])));
  }
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const float c = cs[lane * 2 + p], s = sn[lane * 2 + p];
    dst[lane * 4 + 2 * p] = n[2 * p] * c - n[2 * p + 1] * s;
    dst[lane * 4 + 2 * p + 1] = n[2 * p + 1] * c + n[2 * p] * s;
  }
}
