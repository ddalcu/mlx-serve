// A joined q|k|v projection [B, S, (HQ + 2 HK) D] (D = 128) into the attention's q, k, v: q and k RMS-normed per head
// and roped from position 0, v copied, each bit for bit as MLX's rms_norm (rms_norm_small at axis 128: 16 lanes of 8
// elements, cooperative_groups' warp reduce) and MLX's non-traditional rope (theta = pos * scale *
// exp2(-(i / (D/2)) * log2(base)), f32 cos and sin, one rounding). Outputs are stored [B, S, heads, D] (the caller
// views them head-major, so the attention's output merges its heads without a copy). One warp per (row, head); lanes
// 0..15 hold 8 elements each, lane l's rope partners sit in lane l ^ 8. prm: [eps, log2(base), scale].
// Needs <cooperative_groups/reduce.h> (header).
constexpr int D = 128;
constexpr int HALF = D / 2;
constexpr int V = 8;
constexpr int NH = HQ + 2 * HK;
auto warp = cg::tiled_partition<32>(cg::this_thread_block());
const long wid = ((long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
const int lane = threadIdx.x & 31;
const long B = qkv_shape[0];
const long S = qkv_shape[1];
if (wid >= B * S * NH) return;
const int hh = (int)(wid % NH);
const long row = wid / NH;
const long b = row / S;
const long t = row - b * S;
const bool active = lane < D / V;
const int c0 = (lane & 15) * V;
T xv[V];
// A row-contiguous qkv at a nonzero offset (MLX passes it without a copy) may start off a 16-byte boundary: then it is
// read element by element, the same values.
const bool vec = (reinterpret_cast<size_t>(qkv) & 15) == 0;
uint4 raw = make_uint4(0, 0, 0, 0);
if (active) {
  const T* src = qkv + row * (long)(NH * D) + hh * D + c0;
  if (vec) {
    raw = *reinterpret_cast<const uint4*>(src);
  } else {
    T* p = reinterpret_cast<T*>(&raw);
#pragma unroll
    for (int j = 0; j < V; ++j) p[j] = src[j];
  }
}
{
  const T* p = reinterpret_cast<const T*>(&raw);
#pragma unroll
  for (int j = 0; j < V; ++j) xv[j] = p[j];
}
const int heads = hh < HQ ? HQ : HK;
const int head = hh < HQ ? hh : (hh < HQ + HK ? hh - HQ : hh - HQ - HK);
T* dst = hh < HQ ? q : (hh < HQ + HK ? k : v);
T* out = dst + ((b * S + t) * heads + head) * (long)D + c0;
if (hh >= HQ + HK) {
  if (active) *reinterpret_cast<uint4*>(out) = raw;
  return;
}
float ss = 0.0f;
#pragma unroll
for (int j = 0; j < V; ++j) {
  const float f = static_cast<float>(xv[j]);
  ss += f * f;
}
ss = cg::reduce(warp, ss, cg::plus<float>());
const float inv = rsqrt(ss / static_cast<float>(D) + prm[0]);
const T* w = (hh < HQ ? qw : kw) + c0;
float n[V], m[V];
#pragma unroll
for (int j = 0; j < V; ++j) n[j] = static_cast<float>(w[j] * static_cast<T>(static_cast<float>(xv[j]) * inv));
#pragma unroll
for (int j = 0; j < V; ++j) m[j] = __shfl_xor_sync(0xffffffff, n[j], 8);
if (!active) return;
const bool first = lane < 8;
const float L = prm[2] * static_cast<float>(t);
uint4 ov;
T* o = reinterpret_cast<T*>(&ov);
#pragma unroll
for (int j = 0; j < V; ++j) {
  const int p = (first ? c0 : c0 - HALF) + j;
  const float d = static_cast<float>(p) / static_cast<float>(HALF);
  const float theta = L * exp2(-d * prm[1]);
  const float cs = cos(theta);
  const float sn = sin(theta);
  const float x1 = first ? n[j] : m[j];
  const float x2 = first ? m[j] : n[j];
  o[j] = static_cast<T>(first ? x1 * cs - x2 * sn : x1 * sn + x2 * cs);
}
*reinterpret_cast<uint4*>(out) = ov;
