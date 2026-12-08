const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint tile_idx = threadgroup_position_in_grid.z;
if (tile_idx >= tile_count[0]) return;

const uint n_base = (threadgroup_position_in_grid.y * uint(SGS_PER_TG) + sg) * uint(ROWS_PER_SG);
const uint eid = tiles[tile_idx * 3u];
const uint start = tiles[tile_idx * 3u + 1u];
const uint cnt = tiles[tile_idx * 3u + 2u];
const size_t K_c = size_t(K) / 16u;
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
      if (off >= uint(K)) continue; \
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
        const size_t chunk = (size_t(eid) * size_t(N) + size_t(n)) * K_c + size_t(off >> 4); \
        const size_t gbase = (size_t(eid) * size_t(N) + size_t(n)) * K_gs + size_t(gi); \
        const mlxserve_q16 wg = mlxserve_aff_load16<BITS>(wg_q, chunk); \
        const mlxserve_q16 wu = mlxserve_aff_load16<BITS>(wu_q, chunk); \
        const float sjg = float(g_scales[gbase]), bjg = float(g_biases[gbase]); \
        const float sju = float(u_scales[gbase]), bju = float(u_biases[gbase]); \
        for (uint t = 0u; t < C; ++t) { \
          const uint4 dx0 = hx0[t]; \
          const uint4 dx1 = hx1[t]; \
          const T2 p0 = as_type<T2>(dx0.x), p1 = as_type<T2>(dx0.y), p2 = as_type<T2>(dx0.z), p3 = as_type<T2>(dx0.w); \
          const T2 p4 = as_type<T2>(dx1.x), p5 = as_type<T2>(dx1.y), p6 = as_type<T2>(dx1.z), p7 = as_type<T2>(dx1.w); \
          const float fx[16] = { \
            float(p0.x), float(p0.y), float(p1.x), float(p1.y), \
            float(p2.x), float(p2.y), float(p3.x), float(p3.y), \
            float(p4.x), float(p4.y), float(p5.x), float(p5.y), \
            float(p6.x), float(p6.y), float(p7.x), float(p7.y), \
          }; \
          const float dxs = hxs[t]; \
          const float dg = mlxserve_aff_dot8x2<BITS>(wg.lo, wg.hi, fx); \
          const float du = mlxserve_aff_dot8x2<BITS>(wu.lo, wu.hi, fx); \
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
  case 4u: GU_RUN_HOIST(4u); break;
  default: break;
}
#undef GU_RUN_HOIST
