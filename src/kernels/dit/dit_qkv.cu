// dit_qkv.metal on CUDA, q, k and v each read from its own projection (or one bound three times): head split, per-head
// RMS norm (rounded to bf16) and complex-pair RoPE on q and k, heads-major out. One warp per (slot, row), four columns per lane.
const int slot = blockIdx.x * 8 + (threadIdx.x >> 5);
if (slot >= H + 2 * KV) return;
const int l = blockIdx.y;
const int L = yq_shape[0];
const int lane = threadIdx.x & 31;
const bool is_q = slot < H;
const bool is_k = !is_q && slot < H + KV;
const int head = is_q ? slot : (is_k ? slot - H : slot - H - KV);
const int width = is_q ? yq_shape[1] : (is_k ? yk_shape[1] : yv_shape[1]);
const auto* src = (is_q ? yq + QO : (is_k ? yk + KO : yv + VO)) + (size_t)l * width + head * 128 + lane * 4;
auto* dst = (is_q ? q : (is_k ? k : vo)) + ((size_t)head * L + l) * 128 + lane * 4;
if (!is_q && !is_k) {
#pragma unroll
  for (int i = 0; i < 4; ++i) dst[i] = src[i];
  return;
}
float n[4];
float ss = 0;
#pragma unroll
for (int i = 0; i < 4; ++i) {
  n[i] = static_cast<float>(src[i]);
  ss += n[i] * n[i];
}
#pragma unroll
for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
const float inv = rsqrtf(ss / 128.0f + eps[0]);
const auto* nw = (is_q ? qn : kn) + lane * 4;
#pragma unroll
for (int i = 0; i < 4; ++i) {
  n[i] = static_cast<float>(static_cast<__nv_bfloat16>(n[i] * inv * static_cast<float>(nw[i])));
}
#pragma unroll
for (int p = 0; p < 2; ++p) {
  const float c = cs[l * 64 + lane * 2 + p];
  const float s = sn[l * 64 + lane * 2 + p];
  dst[2 * p] = n[2 * p] * c - n[2 * p + 1] * s;
  dst[2 * p + 1] = n[2 * p + 1] * c + n[2 * p] * s;
}
