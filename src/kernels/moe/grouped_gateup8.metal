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

#define GU_RUN_HOIST(C) \
  do { \
    uint r[C]; \
    float g_acc[ROWS_PER_SG][C]; \
    float u_acc[ROWS_PER_SG][C]; \
    for (uint t = 0u; t < C; ++t) r[t] = sorted_rows[start + t]; \
    for (uint rr = 0u; rr < uint(ROWS_PER_SG); ++rr) { \
      for (uint t = 0u; t < C; ++t) { \
        g_acc[rr][t] = 0.0f; \
        u_acc[rr][t] = 0.0f; \
      } \
    } \
    for (uint k_base = 0u; k_base < uint(K); k_base += 512u) { \
      const uint off = k_base + lane * 16u; \
      const uint gi = off / uint(GS); \
      uint4 hx0[C]; \
      uint4 hx1[C]; \
      float hxs[C]; \
      for (uint t = 0u; t < C; ++t) { \
        const device uint4* xp4 = (const device uint4*)(x + size_t(r[t]) * size_t(K) + size_t(off)); \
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
        const uint4 pg = *((const device uint4*)(wg_q + wbase + (off >> 2))); \
        const uint4 pu = *((const device uint4*)(wu_q + wbase + (off >> 2))); \
        const uchar4 g0 = as_type<uchar4>(pg.x), g1 = as_type<uchar4>(pg.y), g2 = as_type<uchar4>(pg.z), g3 = as_type<uchar4>(pg.w); \
        const uchar4 u0 = as_type<uchar4>(pu.x), u1 = as_type<uchar4>(pu.y), u2 = as_type<uchar4>(pu.z), u3 = as_type<uchar4>(pu.w); \
        const float sjg = float(g_scales[gbase]), bjg = float(g_biases[gbase]); \
        const float sju = float(u_scales[gbase]), bju = float(u_biases[gbase]); \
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
          const float dg = \
            ((float(g0.x) * f0 + float(g0.y) * f1) + (float(g0.z) * f2 + float(g0.w) * f3)) + \
            ((float(g1.x) * f4 + float(g1.y) * f5) + (float(g1.z) * f6 + float(g1.w) * f7)) + \
            ((float(g2.x) * f8 + float(g2.y) * f9) + (float(g2.z) * f10 + float(g2.w) * f11)) + \
            ((float(g3.x) * f12 + float(g3.y) * f13) + (float(g3.z) * f14 + float(g3.w) * f15)); \
          const float du = \
            ((float(u0.x) * f0 + float(u0.y) * f1) + (float(u0.z) * f2 + float(u0.w) * f3)) + \
            ((float(u1.x) * f4 + float(u1.y) * f5) + (float(u1.z) * f6 + float(u1.w) * f7)) + \
            ((float(u2.x) * f8 + float(u2.y) * f9) + (float(u2.z) * f10 + float(u2.w) * f11)) + \
            ((float(u3.x) * f12 + float(u3.y) * f13) + (float(u3.z) * f14 + float(u3.w) * f15)); \
          g_acc[rr][t] += dg * sjg + dxs * bjg; \
          u_acc[rr][t] += du * sju + dxs * bju; \
        } \
      } \
    } \
    for (uint rr = 0u; rr < uint(ROWS_PER_SG); ++rr) { \
      const uint n = n_base + rr; \
      if (n >= uint(N)) continue; \
      for (uint t = 0u; t < C; ++t) { \
        const float sg_sum = simd_sum(g_acc[rr][t]); \
        const float su_sum = simd_sum(u_acc[rr][t]); \
        if (lane == 0u) { \
          const T gt = T(sg_sum); \
          const T ut = T(su_sum); \
          const T sig = sigtab[as_type<ushort>(gt)]; \
          y[size_t(start + t) * size_t(N) + size_t(n)] = (gt * sig) * ut; \
        } \
      } \
    } \
  } while (0)

switch (cnt) {
  case 1u: GU_RUN_HOIST(1u); break;
  case 2u: GU_RUN_HOIST(2u); break;
  case 3u: GU_RUN_HOIST(3u); break;
  default: GU_RUN_HOIST(4u); break;
}
#undef GU_RUN_HOIST
