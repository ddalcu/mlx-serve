// dec_ffn_in, launch 1: y = wo_b(oa) for R rows (mxfp8: e4m3 words, an e8m0 exponent per 32), then each output column's
// hc expand x1 = post * y + comb . x and the collapse hv = pre . x1. NR = 4 selects the matrix units.
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const int tg = int(threadgroup_position_in_grid.x);
const int tid = int(thread_index_in_threadgroup);
const int nb = tg * (NSG * NR) + int(sg) * NR;
constexpr int KW = K / 4, KG = K / 32, STEPS = K / 512;
// The epilogue's stream columns, loaded before the K loop.
float sv[HC];
if (tid < R * NSG * NR) {
  const int r = tid / (NSG * NR), c = tid % (NSG * NR);
  for (int j = 0; j < HC; ++j) sv[j] = float(x[((size_t)r * HC + j) * D + tg * (NSG * NR) + c]);
}
threadgroup float ys[R * NSG * NR * (NR == 4 ? NSG : 1)];
if constexpr (NR == 4) {
  // One 32-column tile per threadgroup. Split K eight ways for enough independent tiles.
  const short fm = short(((lane >> 2) & 4) | ((lane >> 1) & 3));
  const short f4 = short(((lane >> 2) & 2) | (lane & 1));
  const uint k = sg * 64 + f4 * 16;
  const bool live = fm < R;
  float tile[16] = {};
  if constexpr (BITS != 0) {
    dsv41_nax_affine<BITS, GS, K, NSG, R, true>(tile, w_q, (const device bfloat*)scales, wo_bias,
        oa + (live ? fm : 0) * K, tg * 32 + fm, k, live, ushort(lane));
  } else {
    dsv41_nax_rows rows;
    for (int j = 0; j < 4; ++j) {
      const uint row = tg * 32 + fm + j * 8;
      rows.w[j] = (const device uint4*)w_q + row * (K / 16) + k / 16;
      rows.s[j] = (const device uchar*)scales + row * KG + k / 32;
    }
    dsv41_nax_mxfp8<K / (64 * NSG), 4 * NSG, 2 * NSG, 8 * NSG>(tile, rows, dsv41_nax_head(rows),
        (const device uint4*)oa + (live ? fm : 0) * (K / 8) + k / 8, live, ushort(lane));
  }
  if (live) {
    threadgroup float* dst = ys + (sg * R + fm) * 32 + f4 * 4;
    for (int i = 0; i < 4; ++i) {
      dst[i] = tile[i];
      dst[16 + i] = tile[8 + i];
    }
  }
} else if constexpr (BITS != 0) {
  float acc[NR][R] = {};
  for (int s = 0; s < STEPS; ++s) {
    const uint start = s * 512 + lane * 16;
    dsv41_affine_chunk chunks[NR];
    for (int j = 0; j < NR; ++j)
      chunks[j] = dsv41_load<BITS, GS>(w_q, (const device bfloat*)scales, wo_bias, (nb + j) * K + start);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint k = start + i * 4;
      float4 weights[NR];
      for (int j = 0; j < NR; ++j)
        weights[j] = dsv41_affine4<BITS>(chunks[j], i);
      for (int r = 0; r < R; ++r) {
        const float4 v = float4(*(const device bfloat4*)(oa + r * K + k));
        for (int j = 0; j < NR; ++j) acc[j][r] += metal::dot(v, weights[j]);
      }
    }
  }
  for (int j = 0; j < NR; ++j) for (int r = 0; r < R; ++r) {
    const float v = metal::simd_sum(acc[j][r]);
    if (lane == 0) ys[r * (NSG * NR) + int(sg) * NR + j] = v;
  }
} else {
  const device uint4* wr[NR];
  const device uchar* sr[NR];
  for (int j = 0; j < NR; ++j) {
    wr[j] = (const device uint4*)(w_q + (size_t)(nb + j) * KW);
    sr[j] = (const device uchar*)scales + (size_t)(nb + j) * KG;
  }
  float acc[NR][R];
  for (int j = 0; j < NR; ++j) for (int r = 0; r < R; ++r) acc[j][r] = 0.0f;
  for (int s0 = 0; s0 < STEPS; s0 += U) {
    uint4 q[U][NR];
    uint e[U][NR];
    for (int u = 0; u < U; ++u) for (int j = 0; j < NR; ++j) {
      q[u][j] = wr[j][(s0 + u) * 32 + lane];
      e[u][j] = uint(sr[j][(s0 + u) * 16 + lane / 2]);
    }
    for (int u = 0; u < U; ++u) {
      const int s = s0 + u;
      float wv[NR][16], sc[NR];
      for (int j = 0; j < NR; ++j) {
        // e8m0 as 2^(e - 127), times the 2^8 the e4m3 bit placement leaves out.
        sc[j] = as_type<float>(e[u][j] == 0u ? 0x400000u : (e[u][j] << 23)) * 256.0f;
        const uint words[4] = {q[u][j].x, q[u][j].y, q[u][j].z, q[u][j].w};
        for (int i = 0; i < 4; ++i) {
          const float2 lo = mlxserve_e4m3x2(words[i]);
          const float2 hi = mlxserve_e4m3x2(words[i] >> 8);
          wv[j][4 * i + 0] = lo.x;
          wv[j][4 * i + 1] = hi.x;
          wv[j][4 * i + 2] = lo.y;
          wv[j][4 * i + 3] = hi.y;
        }
      }
      for (int r = 0; r < R; ++r) {
        const device uint4* xp = (const device uint4*)(oa + (size_t)r * K) + s * 64 + lane * 2;
        const uint4 a = xp[0], b = xp[1];
        const uint wd[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        float xf[16];
        for (int i = 0; i < 8; ++i) {
          xf[2 * i] = as_type<float>(wd[i] << 16);
          xf[2 * i + 1] = as_type<float>(wd[i] & 0xffff0000u);
        }
        for (int j = 0; j < NR; ++j) {
          float d = 0.0f;
          for (int i = 0; i < 16; ++i) d += xf[i] * wv[j][i];
          acc[j][r] += d * sc[j];
        }
      }
    }
  }
  for (int j = 0; j < NR; ++j) for (int r = 0; r < R; ++r) {
    const float v = metal::simd_sum(acc[j][r]);
    if (lane == 0) ys[r * (NSG * NR) + int(sg) * NR + j] = v;
  }
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
// The arrival counters of launch 2.
if (tg == 0 && tid < 16) ctr[tid] = 0u;
if (tid < R * NSG * NR) {
  const int r = tid / (NSG * NR), c = tid % (NSG * NR);
  const int n = tg * (NSG * NR) + c;
  float sum = ys[tid];
  if constexpr (NR == 4) for (int i = 1; i < NSG; ++i) sum += ys[i * R * 32 + tid];
  const float yv = float(T(sum));
  const auto po = spost + r * HC;
  const auto cb = scomb + r * HC * HC;
  const auto pr = spre + r * HC;
  float h = 0.0f;
  for (int i = 0; i < HC; ++i) {
    float a = 0.0f;
    for (int j = 0; j < HC; ++j) a = metal::fma(cb[j * HC + i], sv[j], a);
    const T o = T(metal::fma(po[i], yv, a));
    x1[((size_t)r * HC + i) * D + n] = o;
    h = metal::fma(pr[i], float(o), h);
  }
  hv[(size_t)r * D + n] = T(h);
}
