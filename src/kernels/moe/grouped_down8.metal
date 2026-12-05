const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint tile_idx = threadgroup_position_in_grid.z;
if (tile_idx >= tile_count[0]) return;

const uint n_base = (threadgroup_position_in_grid.y * uint(SGS_PER_TG) + sg) * uint(ROWS_PER_SG);
const uint eid = tiles[tile_idx * 3u];
const uint start = tiles[tile_idx * 3u + 1u];
const uint cnt = tiles[tile_idx * 3u + 2u];
const size_t K_w = size_t(K) / 4u;
const size_t K_gs = size_t(K) / size_t(GS);
typedef vec<T, 2> T2;

#define DN_RUN_HOIST(C) \
  do { \
    float acc[ROWS_PER_SG][C]; \
    for (uint rr = 0u; rr < uint(ROWS_PER_SG); ++rr) { \
      for (uint t = 0u; t < C; ++t) acc[rr][t] = 0.0f; \
    } \
    for (uint k_base = 0u; k_base < uint(K); k_base += 512u) { \
      const uint off = k_base + lane * 16u; \
      const uint gi = off / uint(GS); \
      uint4 hx0[C]; \
      uint4 hx1[C]; \
      float hxs[C]; \
      for (uint t = 0u; t < C; ++t) { \
        const device uint4* xp4 = (const device uint4*)(x + size_t(start + t) * size_t(K) + size_t(off)); \
        hx0[t] = xp4[0]; \
        hx1[t] = xp4[1]; \
        const T2 q0 = as_type<T2>(hx0[t].x), q1 = as_type<T2>(hx0[t].y), q2 = as_type<T2>(hx0[t].z), q3 = as_type<T2>(hx0[t].w); \
        const T2 q4 = as_type<T2>(hx1[t].x), q5 = as_type<T2>(hx1[t].y), q6 = as_type<T2>(hx1[t].z), q7 = as_type<T2>(hx1[t].w); \
        hxs[t] = ((float(q0.x) + float(q0.y)) + (float(q1.x) + float(q1.y))) + \
                 ((float(q2.x) + float(q2.y)) + (float(q3.x) + float(q3.y))) + \
                 ((float(q4.x) + float(q4.y)) + (float(q5.x) + float(q5.y))) + \
                 ((float(q6.x) + float(q6.y)) + (float(q7.x) + float(q7.y))); \
      } \
      for (uint rr = 0u; rr < uint(ROWS_PER_SG); ++rr) { \
        const uint n = n_base + rr; \
        if (n >= uint(N)) continue; \
        const size_t wbase = (size_t(eid) * size_t(N) + size_t(n)) * K_w; \
        const size_t gbase = (size_t(eid) * size_t(N) + size_t(n)) * K_gs + size_t(gi); \
        const uint4 pw = *((const device uint4*)(w_q + wbase + (off >> 2))); \
        const uchar4 w0 = as_type<uchar4>(pw.x), w1 = as_type<uchar4>(pw.y), w2 = as_type<uchar4>(pw.z), w3 = as_type<uchar4>(pw.w); \
        const float sj = float(scales[gbase]), bj = float(biases[gbase]); \
        for (uint t = 0u; t < C; ++t) { \
          const uint4 dx0 = hx0[t]; \
          const uint4 dx1 = hx1[t]; \
          const float dxs = hxs[t]; \
          const T2 p0 = as_type<T2>(dx0.x), p1 = as_type<T2>(dx0.y), p2 = as_type<T2>(dx0.z), p3 = as_type<T2>(dx0.w); \
          const T2 p4 = as_type<T2>(dx1.x), p5 = as_type<T2>(dx1.y), p6 = as_type<T2>(dx1.z), p7 = as_type<T2>(dx1.w); \
          const float f0 = float(p0.x), f1 = float(p0.y), f2 = float(p1.x), f3 = float(p1.y); \
          const float f4 = float(p2.x), f5 = float(p2.y), f6 = float(p3.x), f7 = float(p3.y); \
          const float f8 = float(p4.x), f9 = float(p4.y), f10 = float(p5.x), f11 = float(p5.y); \
          const float f12 = float(p6.x), f13 = float(p6.y), f14 = float(p7.x), f15 = float(p7.y); \
          const float dp = \
            ((float(w0.x) * f0 + float(w0.y) * f1) + (float(w0.z) * f2 + float(w0.w) * f3)) + \
            ((float(w1.x) * f4 + float(w1.y) * f5) + (float(w1.z) * f6 + float(w1.w) * f7)) + \
            ((float(w2.x) * f8 + float(w2.y) * f9) + (float(w2.z) * f10 + float(w2.w) * f11)) + \
            ((float(w3.x) * f12 + float(w3.y) * f13) + (float(w3.z) * f14 + float(w3.w) * f15)); \
          acc[rr][t] += dp * sj + dxs * bj; \
        } \
      } \
    } \
    for (uint rr = 0u; rr < uint(ROWS_PER_SG); ++rr) { \
      const uint n = n_base + rr; \
      if (n >= uint(N)) continue; \
      for (uint t = 0u; t < C; ++t) { \
        const float sum = simd_sum(acc[rr][t]); \
        if (lane == 0u) { \
          y[size_t(start + t) * size_t(N) + size_t(n)] = T(sum); \
        } \
      } \
    } \
  } while (0)

switch (cnt) {
  case 1u: DN_RUN_HOIST(1u); break;
  case 2u: DN_RUN_HOIST(2u); break;
  case 3u: DN_RUN_HOIST(3u); break;
  default: DN_RUN_HOIST(4u); break;
}
#undef DN_RUN_HOIST
