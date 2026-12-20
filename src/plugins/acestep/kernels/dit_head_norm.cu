// The CUDA twin of dit_head_norm.metal: [1, L, H*128] -> per-head RMSNorm -> [1, H, L, 128]; a warp per (head, t).
const int L = y_shape[1];
const int NT = y_shape[2];
const int lane = threadIdx.x & 31;
const int head = blockIdx.x * 8 + (threadIdx.x >> 5);
const int t = blockIdx.y;
if (head >= H || t >= L) return;
const size_t src_off = (size_t)t * (size_t)NT + (size_t)head * 128;
T* dst = q + ((size_t)head * (size_t)L + (size_t)t) * 128;
const int d = lane * 4;
float v[4];
float ss = 0.0f;
for (int i = 0; i < 4; ++i) {
  v[i] = static_cast<float>(y[src_off + d + i]);
  ss += v[i] * v[i];
}
for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
const float inv = rsqrtf(ss / 128.0f + eps[0]);
for (int i = 0; i < 4; ++i) dst[d + i] = static_cast<T>(v[i] * inv * static_cast<float>(qn[d + i]));
