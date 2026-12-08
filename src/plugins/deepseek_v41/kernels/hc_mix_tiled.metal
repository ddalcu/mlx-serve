constexpr uint WG = 256;
const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const int mb = threadgroup_position_in_grid.x, l0 = threadgroup_position_in_grid.y * R;
const int N = fn_shape[1], MIX = fn_shape[0], L = x_shape[0];
threadgroup float dots[TG / 32][R * M], squares[TG / 32][R];

#ifdef HC_NORM
if (mb >= MIX / M) {
  const int l = l0 + mb - MIX / M;
  if (l >= L) return;
  T held[(D + WG - 1) / WG];
  #pragma clang loop unroll(full)
  for (int stripe = 0; stripe < TG / WG; ++stripe) {
    float ss = 0.0f;
    #pragma clang loop unroll(full)
    for (int chunk = 0; chunk < (D + TG - 1) / TG; ++chunk) {
      const int d = chunk * TG + stripe * WG + tid;
      if (d >= D) continue;
      float h = 0.0f;
      for (int j = 0; j < HC; ++j) h += cpre[l * HC + j] * float(x[(size_t(l) * HC + j) * D + d]);
      const T hb = T(h);
      held[chunk * (TG / WG) + stripe] = hb;
      ss += float(hb) * float(hb);
    }
    const float s = metal::simd_sum(ss);
    if (lane == 0) squares[stripe * (WG / 32) + sg][0] = s;
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (int g = 0; g < TG / 32; ++g) tot += squares[g][0];
  const float inv = metal::precise::rsqrt(tot / float(D) + eps[0]);
  #pragma clang loop unroll(full)
  for (int i = 0; i < (D + WG - 1) / WG; ++i) {
    const int d = i * WG + tid;
    if (d >= D) continue;
    const size_t o = size_t(l) * D + d;
    const T normed = T(float(held[i]) * inv);
    h_out[o] = w[d] * normed;
    if (H2 != 0) h2[o] = w2[d] * normed;
  }
  return;
}
#endif

const int m0 = mb * M;
// Each pass owns eight of the original SIMD groups. Keep their lane subsets and sum order.
#pragma clang loop unroll(disable)
for (uint start = 0; start < TG; start += WG) {
  float d[R][M] = {}, ss[R] = {};
  for (int k = start + tid; k < N; k += TG) {
    float fv[M];
    #pragma clang loop unroll(full)
    for (int j = 0; j < M; ++j) fv[j] = fn[size_t(m0 + j) * N + k];
    #pragma clang loop unroll(full)
    for (int r = 0; r < R; ++r) {
      const float v = l0 + r < L ? float(x[size_t(l0 + r) * N + k]) : 0.0f;
      #pragma clang loop unroll(full)
      for (int j = 0; j < M; ++j) d[r][j] += v * fv[j];
      ss[r] += v * v;
    }
  }
  #pragma clang loop unroll(full)
  for (int r = 0; r < R; ++r) {
    #pragma clang loop unroll(full)
    for (int j = 0; j < M; ++j) {
      const float v = metal::simd_sum(d[r][j]);
      if (lane == 0) dots[start / 32 + sg][r * M + j] = v;
    }
    const float v = metal::simd_sum(ss[r]);
    if (lane == 0) squares[start / 32 + sg][r] = v;
  }
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
if (tid < R * M) {
  const int r = tid / M, j = tid % M;
  float a = 0.0f, b = 0.0f;
  for (int g = 0; g < TG / 32; ++g) { a += dots[g][tid]; b += squares[g][r]; }
  if (l0 + r < L) z[(l0 + r) * MIX + m0 + j] = a * metal::precise::rsqrt(b / float(N) + eps[0]) * scale[m0 + j] + base[m0 + j];
}
