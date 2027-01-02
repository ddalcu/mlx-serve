// dec_ffn_in_expand: post-tpSum FFN entry expand and collapse (`x1 = post * y + comb . x`, `hv = pre . x1`) for R = 1..6
// rows, zeroing launch 2's arrival counters so `dec_ffn_in_post` runs immediately under tensor parallelism.
using T4 = metal::vec<T, 4>;
constexpr uint NCH = uint(D / 4);
const uint gid = thread_position_in_grid.x;
if (gid < 16u) ctr[gid] = 0u;
if (gid >= uint(R) * NCH) return;
const uint r = gid / NCH;
const uint q = gid % NCH;
const T4 yq = ((const device T4*)(y + size_t(r) * D))[q];
T4 sv[HC];
#pragma unroll
for (int j = 0; j < HC; ++j) sv[j] = ((const device T4*)(x + (size_t(r) * HC + j) * D))[q];
float po[HC], pr[HC], cb[HC * HC];
#pragma unroll
for (int i = 0; i < HC; ++i) {
  po[i] = spost[r * HC + i];
  pr[i] = spre[r * HC + i];
  #pragma unroll
  for (int j = 0; j < HC; ++j) cb[j * HC + i] = scomb[(r * HC + j) * HC + i];
}
float4 h = float4(0.0f);
#pragma unroll
for (int i = 0; i < HC; ++i) {
  T4 out_i;
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
    float a = 0.0f;
    #pragma unroll
    for (int j = 0; j < HC; ++j) a = metal::fma(cb[j * HC + i], float(sv[j][k]), a);
    const T o = T(metal::fma(po[i], float(yq[k]), a));
    out_i[k] = o;
    h[k] = metal::fma(pr[i], float(o), h[k]);
  }
  ((device T4*)(x1 + (size_t(r) * HC + i) * D))[q] = out_i;
}
((device T4*)(hv + size_t(r) * D))[q] = T4(T(h[0]), T(h[1]), T(h[2]), T(h[3]));
