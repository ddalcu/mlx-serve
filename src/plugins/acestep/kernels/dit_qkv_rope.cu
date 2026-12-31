// The CUDA twin of dit_qkv_rope.metal: q|k|v head split, q/k per-head RMSNorm and half-split RoPE; a warp per (slot, t).
const int L = y_shape[1];
const int NT = y_shape[2];
const int lane = threadIdx.x & 31;
const int slot = blockIdx.x * 8 + (threadIdx.x >> 5);
const int t = blockIdx.y;
if (slot >= H + 2 * KV || t >= L) return;
const bool is_q = slot < H;
const bool is_k = !is_q && slot < H + KV;
const int head = is_q ? slot : (is_k ? slot - H : slot - H - KV);
const size_t src_off = (size_t)t * (size_t)NT + (size_t)(is_q ? head : (is_k ? H + head : H + KV + head)) * 128;
T* dst = (is_q ? q : (is_k ? k : vo)) + ((size_t)head * (size_t)L + (size_t)t) * 128;
const int d0 = lane * 2;
const float lo[2] = {static_cast<float>(y[src_off + d0]), static_cast<float>(y[src_off + d0 + 1])};
const float hi[2] = {static_cast<float>(y[src_off + 64 + d0]), static_cast<float>(y[src_off + 64 + d0 + 1])};
if (!is_q && !is_k) {
  for (int i = 0; i < 2; ++i) {
    dst[d0 + i] = static_cast<T>(lo[i]);
    dst[64 + d0 + i] = static_cast<T>(hi[i]);
  }
  return;
}
float ss = lo[0] * lo[0] + lo[1] * lo[1] + hi[0] * hi[0] + hi[1] * hi[1];
for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
const float inv = rsqrtf(ss / 128.0f + eps[0]);
const T* nw = is_q ? qn : kn;
for (int i = 0; i < 2; ++i) {
  const float nlo = static_cast<float>(static_cast<T>(lo[i] * inv * static_cast<float>(nw[d0 + i])));
  const float nhi = static_cast<float>(static_cast<T>(hi[i] * inv * static_cast<float>(nw[64 + d0 + i])));
  const float ang = (float)t * inv_freq[d0 + i];
  const float cs = cosf(ang);
  const float sn = sinf(ang);
  dst[d0 + i] = static_cast<T>(nlo * cs - nhi * sn);
  dst[64 + d0 + i] = static_cast<T>(nhi * cs + nlo * sn);
}
