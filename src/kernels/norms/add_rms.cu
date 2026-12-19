// s = h + d (rounded), y = w * round(s * rsqrt(mean(s^2) + eps)) in one pass: MLX's add, then MLX's rms_norm bit for
// bit. The sum of squares takes rms_norm_small's exact order for H = BS * NCH * 8 (H = 4096: 128 threads, 4 chunks):
// thread t holds vectors t, BS + t, ... of 8 elements, sums them in order, then cooperative_groups' reduce within each
// warp and across the warps (MLX's BlockBroadcastReduce). y rows at stride H + PAD (pad columns never written).
// Needs <cooperative_groups/reduce.h> (header).
constexpr int V = 8;
constexpr int BS = 128;
constexpr int NCH = H / (BS * V);
__shared__ float part[BS / 32];
auto block = cg::this_thread_block();
auto warp = cg::tiled_partition<32>(block);
const long r = blockIdx.x;
const int t = threadIdx.x;
// A row-contiguous input at a nonzero offset (MLX passes it without a copy) may start off a 16-byte boundary: then
// every input is read element by element, the same values in the same order.
const bool vec = ((reinterpret_cast<size_t>(h) | reinterpret_cast<size_t>(d) | reinterpret_cast<size_t>(w)) & 15) == 0;
auto load8 = [&](const T* p) {
  uint4 v;
  if (vec) {
    v = *reinterpret_cast<const uint4*>(p);
  } else {
    T* q = reinterpret_cast<T*>(&v);
#pragma unroll
    for (int j = 0; j < V; ++j) q[j] = p[j];
  }
  return v;
};
float x[NCH][V];
float ss = 0.0f;
#pragma unroll
for (int i = 0; i < NCH; ++i) {
  const long off = r * (long)H + (long)(BS * i + t) * V;
  uint4 hv = load8(h + off);
  uint4 dv = load8(d + off);
  const T* hp = reinterpret_cast<const T*>(&hv);
  const T* dp = reinterpret_cast<const T*>(&dv);
  uint4 sv;
  T* sp = reinterpret_cast<T*>(&sv);
#pragma unroll
  for (int j = 0; j < V; ++j) {
    sp[j] = static_cast<T>(static_cast<float>(hp[j]) + static_cast<float>(dp[j]));  // MLX's add (docs/CUDA.md)
    x[i][j] = static_cast<float>(sp[j]);
    ss += x[i][j] * x[i][j];
  }
  *reinterpret_cast<uint4*>(s + off) = sv;
}
ss = cg::reduce(warp, ss, cg::plus<float>());
if (warp.thread_rank() == 0) part[warp.meta_group_rank()] = ss;
block.sync();
float tot = warp.thread_rank() < warp.meta_group_size() ? part[warp.thread_rank()] : 0.0f;
tot = cg::reduce(warp, tot, cg::plus<float>());
const float inv = rsqrt(tot / static_cast<float>(H) + eps[0]);
#pragma unroll
for (int i = 0; i < NCH; ++i) {
  const int c = (BS * i + t) * V;
  uint4 wv = load8(w + c);
  const T* wp = reinterpret_cast<const T*>(&wv);
  uint4 yv;
  T* yp = reinterpret_cast<T*>(&yv);
#pragma unroll
  for (int j = 0; j < V; ++j) yp[j] = wp[j] * static_cast<T>(x[i][j] * inv);
  *reinterpret_cast<uint4*>(y + r * (long)(H + PAD) + c) = yv;
}
