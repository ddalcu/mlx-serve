// M3 Ultra (non-NAX) grouped MXFP4/MXFP8 decode MoE helpers shared by dec_moe_fp4_up_m3 and dec_moe_fp4_down_m3.
// Each helper decodes an expert's weights once for a group of RG rows (RG <= 4), keeping the original per-row FMA order.

template <int K, int N, int RG, typename T>
inline void dec_fp4_up_group_m3(const device uint32_t* w, const device uint8_t* sc, size_t row, const device T* x, thread const uint* xr, uint lane, thread float (&acc)[RG][2]) {
  constexpr uint KW = K / 8, KG = K / 32, UPL = K / 1024;
  const device uint4* w0 = (const device uint4*)(w + row * KW) + lane;
  const device uint4* w1 = (const device uint4*)(w + (row + N) * KW) + lane;
  const device uint8_t* s0 = sc + row * KG + lane;
  const device uint8_t* s1 = sc + (row + N) * KG + lane;
#pragma unroll
  for (int rr = 0; rr < RG; ++rr) { acc[rr][0] = 0.0f; acc[rr][1] = 0.0f; }
#pragma unroll
  for (uint k = 0; k < UPL; ++k) {
    const uint4 q0 = w0[32 * k], q1 = w1[32 * k];
    const float f0 = dec_fp4_scale(uint(s0[32 * k])), f1 = dec_fp4_scale(uint(s1[32 * k]));
    float d0[RG], d1[RG];
#pragma unroll
    for (int rr = 0; rr < RG; ++rr) { d0[rr] = 0.0f; d1[rr] = 0.0f; }
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const device uint4* xbase = (const device uint4*)(x + size_t(xr[0]) * K) + (32 * k + lane) * 4 + c;
      uint4 xq[RG];
#pragma unroll
      for (int rr = 0; rr < RG; ++rr) xq[rr] = ((const device uint4*)(x + size_t(xr[rr]) * K))[(32 * k + lane) * 4 + c];
      const uint a = c == 0 ? q0.x : c == 1 ? q0.y : c == 2 ? q0.z : q0.w;
      const uint b = c == 0 ? q1.x : c == 1 ? q1.y : c == 2 ? q1.z : q1.w;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float2 wv0 = dec_fp4_pair((a >> (8 * p)) & 0xFFu);
        const float2 wv1 = dec_fp4_pair((b >> (8 * p)) & 0xFFu);
#pragma unroll
        for (int rr = 0; rr < RG; ++rr) {
          const uint wxp = p == 0 ? xq[rr].x : p == 1 ? xq[rr].y : p == 2 ? xq[rr].z : xq[rr].w;
          const float x0 = dec_up_bf(wxp, 0), x1 = dec_up_bf(wxp, 1);
          d0[rr] = fma(x0, wv0.x, d0[rr]);
          d0[rr] = fma(x1, wv0.y, d0[rr]);
          d1[rr] = fma(x0, wv1.x, d1[rr]);
          d1[rr] = fma(x1, wv1.y, d1[rr]);
        }
      }
    }
#pragma unroll
    for (int rr = 0; rr < RG; ++rr) {
      acc[rr][0] = fma(f0, d0[rr], acc[rr][0]);
      acc[rr][1] = fma(f1, d1[rr], acc[rr][1]);
    }
  }
#pragma unroll
  for (int rr = 0; rr < RG; ++rr) {
    acc[rr][0] = simd_sum(acc[rr][0]);
    acc[rr][1] = simd_sum(acc[rr][1]);
  }
}

template <int K, int N, int TOPK, int RG, typename T>
inline void dec_fp4_up_group_store_m3(const device uint32_t* w, const device uint8_t* sc, uint e, uint n_col, const device T* x, thread const uint* idx, thread const float* wt, float limv, uint lane, device T* out) {
  uint xr[RG];
#pragma unroll
  for (int rr = 0; rr < RG; ++rr) xr[rr] = idx[rr] / uint(TOPK);
  float acc[RG][2];
  dec_fp4_up_group_m3<K, N, RG, T>(w, sc, size_t(e) * (2 * N) + n_col, x, xr, lane, acc);
  if (lane == 0) {
#pragma unroll
    for (int rr = 0; rr < RG; ++rr)
      out[(xr[rr] * (TOPK + 1) + idx[rr] % uint(TOPK)) * N + n_col] = dec_up_act<T>(acc[rr][0], acc[rr][1], limv, wt[rr]);
  }
}

template <int K, int RG, typename T>
inline void dec_fp4_down_routed_group_m3(const device uint32_t* w, const device uint8_t* sc, size_t row, const device T* x, thread const uint* xrow, uint first, uint step, thread float (&acc)[RG]) {
  constexpr uint NU = K / 32;
  const device uint4* wp = (const device uint4*)(w + row * (K / 8));
  const device uint8_t* sp = sc + row * (K / 32);
#pragma unroll
  for (int rr = 0; rr < RG; ++rr) acc[rr] = 0.0f;
  for (uint u = first; u < NU; u += step) {
    const uint4 q = wp[u];
    float d[RG];
#pragma unroll
    for (int rr = 0; rr < RG; ++rr) d[rr] = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const uint a = c == 0 ? q.x : c == 1 ? q.y : c == 2 ? q.z : q.w;
      float wf[8];
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float2 wv = dec_fp4_pair((a >> (8 * p)) & 0xFFu);
        wf[2 * p] = wv.x;
        wf[2 * p + 1] = wv.y;
      }
#pragma unroll
      for (int rr = 0; rr < RG; ++rr) {
        const uint4 xq = ((const device uint4*)(x + size_t(xrow[rr]) * K))[u * 4 + c];
        const uint xw[4] = {xq.x, xq.y, xq.z, xq.w};
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          d[rr] = fma(dec_up_bf(xw[p], 0), wf[2 * p], d[rr]);
          d[rr] = fma(dec_up_bf(xw[p], 1), wf[2 * p + 1], d[rr]);
        }
      }
    }
    const float f = dec_fp4_scale(uint(sp[u]));
#pragma unroll
    for (int rr = 0; rr < RG; ++rr) acc[rr] = fma(f, d[rr], acc[rr]);
  }
}

template <int K, int N, int TOPK, int NC, int RG, typename T>
inline void dec_fp4_down_group_store_m3(const device uint32_t* w, const device uint8_t* sc, uint e, uint d0, uint c, const device T* x, thread const uint* idx, uint first, uint step, threadgroup float* part, uint lane) {
  uint xrow[RG];
#pragma unroll
  for (int rr = 0; rr < RG; ++rr) xrow[rr] = (idx[rr] / uint(TOPK)) * uint(TOPK + 1) + idx[rr] % uint(TOPK);
  float acc[RG];
  dec_fp4_down_routed_group_m3<K, RG, T>(w, sc, size_t(e) * N + d0 + c, x, xrow, first, step, acc);
#pragma unroll
  for (int rr = 0; rr < RG; ++rr) {
    float a = acc[rr];
#pragma unroll
    for (uint o = 16; o >= uint(NC); o >>= 1) a += simd_shuffle_xor(a, o);
    if (lane < uint(NC)) part[xrow[rr] * NC + lane] = a;
  }
}

template <int ROWS, int K, int TOPK, typename T>
inline void dec_fp4_down_shared_rows_m3(const device uint32_t* sw, const device uint8_t* ss, size_t row, const device T* x, uint first, uint step, thread float (&acc)[ROWS]) {
  constexpr uint NU = K / 32;
  const device uint4* wp = (const device uint4*)(sw + row * (K / 4));
  const device uint8_t* sp = ss + row * (K / 32);
#pragma unroll
  for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;
  for (uint u = first; u < NU; u += step) {
    const uint4 q0 = wp[2 * u], q1 = wp[2 * u + 1];
    const uint qs[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
    float d[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) d[r] = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const float4 a = dec_up_e4m3x4(qs[2 * c]), b = dec_up_e4m3x4(qs[2 * c + 1]);
#pragma unroll
      for (int r = 0; r < ROWS; ++r) {
        const uint4 xq = ((const device uint4*)(x + size_t(r * (TOPK + 1) + TOPK) * K))[u * 4 + c];
        const float xf[8] = {dec_up_bf(xq.x, 0), dec_up_bf(xq.x, 1), dec_up_bf(xq.y, 0), dec_up_bf(xq.y, 1), dec_up_bf(xq.z, 0), dec_up_bf(xq.z, 1), dec_up_bf(xq.w, 0), dec_up_bf(xq.w, 1)};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          d[r] = fma(xf[i], a[i], d[r]);
          d[r] = fma(xf[4 + i], b[i], d[r]);
        }
      }
    }
    const uint e = uint(sp[u]);
    const float f = as_type<float>(e == 0u ? 0x400000u : (e << 23)) * 256.0f;
#pragma unroll
    for (int r = 0; r < ROWS; ++r) acc[r] = fma(f, d[r], acc[r]);
  }
}
