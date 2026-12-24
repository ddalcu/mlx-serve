// dit_qkv.metal on CUDA, q, k and v each read from its own projection (or one bound three times): head split, per-head
// RMS norm and complex-pair RoPE on q and k, heads-major out. One warp per (slot, row), four columns per lane.
const int slot = blockIdx.x * 8 + (threadIdx.x >> 5);
if (slot >= H + 2 * KV) return;
const int l = blockIdx.y;
const int L = yq_shape[0];
const int lane = threadIdx.x & 31;
const bool is_q = slot < H;
const bool is_k = !is_q && slot < H + KV;
const int head = is_q ? slot : (is_k ? slot - H : slot - H - KV);
const int width = is_q ? yq_shape[1] : (is_k ? yk_shape[1] : yv_shape[1]);
const auto* src = (is_q ? yq + QO : (is_k ? yk + KO : yv + VO)) + (size_t)l * width + head * 128;
auto* dst = (is_q ? q : (is_k ? k : vo)) + ((size_t)head * L + l) * 128;
if (is_q || is_k) {
  norm_rope(dst, src, is_q ? qn : kn, cs + l * 64, sn + l * 64, eps[0]);
} else {
#pragma unroll
  for (int i = lane * 4; i < lane * 4 + 4; ++i) dst[i] = src[i];
}
