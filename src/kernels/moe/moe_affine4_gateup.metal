const uint lane = thread_index_in_simdgroup;
const int row0 = int(thread_position_in_grid.y) * ROWS;
const uint combo = thread_position_in_grid.z;
constexpr uint SLOTS = uint(TOPK + SE);
const uint tok = combo / SLOTS;
const uint e = combo % SLOTS;
uint mate = 64;
if constexpr (PAIR == 1) {
  mate = mlxserve_a4_mate(combo, lane, inds[combo], inds[lane], inds[lane + 32]);
  if (mate == 65) return;
}
const device T* xt = x + size_t(tok) * K;
constexpr int KW2 = K / 16;
constexpr int KG = K / GS;
const bool sh = int(e) >= TOPK;
// Shared rows read their own quant: a fold may bind banks stored wider than the routed ones.
constexpr int SKG = K / SGS;
const size_t row = sh ? size_t(int(e) - TOPK) * N + row0 : size_t(inds[size_t(tok) * TOPK + e]) * N + row0;
const device uint32_t* gw = sh ? sg_q : wg_q;
const device uint32_t* uw = sh ? su_q : wu_q;
const device T* gsc = sh ? sg_scales : g_scales;
const device T* gbi = sh ? sg_biases : g_biases;
const device T* usc = sh ? su_scales : u_scales;
const device T* ubi = sh ? su_biases : u_biases;
float ag2[ROWS] = {0.0f}, au2[ROWS] = {0.0f};
float ag[ROWS] = {0.0f};
float au[ROWS] = {0.0f};
// Hoist the second input's branch out of the dot products.
auto project = [&](bool dual) {
  for (int k = 0; k < K; k += 512) {
    const int kk = k + int(lane) * 16;
    if (kk < K) {
      float xr[16];
      float xs = 0.0f;
      for (int i = 0; i < 16; ++i) { xr[i] = float(xt[kk + i]); xs += xr[i]; }
      float xr2[16];
      float xs2 = 0.0f;
      if (dual) {
        const device T* xt2 = x + size_t(mate / TOPK) * K;
        for (int i = 0; i < 16; ++i) { xr2[i] = float(xt2[kk + i]); xs2 += xr2[i]; }
      }
      const int gi = kk / GS;
      for (int r = 0; r < ROWS; ++r) {
        const size_t sg = (row + r) * (sh ? SKG : KG) + (sh ? kk / SGS : gi);
        const size_t c = (row + r) * KW2 + kk / 16;
        const float dg = sh ? mlxserve_aff_dot16<SBITS>(gw, c, xr) : mlxserve_aff_dot16<BITS, PAIR == 1>(gw, c, xr);
        const float du = sh ? mlxserve_aff_dot16<SBITS>(uw, c, xr) : mlxserve_aff_dot16<BITS, PAIR == 1>(uw, c, xr);
        if (dual) {
          const float dg2 = mlxserve_aff_dot16<BITS, true>(gw, c, xr2);
          const float du2 = mlxserve_aff_dot16<BITS, true>(uw, c, xr2);
          ag2[r] += float(gsc[sg]) * dg2 + float(gbi[sg]) * xs2;
          au2[r] += float(usc[sg]) * du2 + float(ubi[sg]) * xs2;
        }
        ag[r] += float(gsc[sg]) * dg + float(gbi[sg]) * xs;
        au[r] += float(usc[sg]) * du + float(ubi[sg]) * xs;
      }
    }
  }
};
if (mate < 64) project(true); else project(false);
for (int r = 0; r < ROWS; ++r) {
  if (mate < 64) {
    const float g2 = simd_sum(ag2[r]), u2 = simd_sum(au2[r]);
    if (lane == 0) {
      const T gt2 = T(g2);
      y[size_t(mate) * N + row0 + r] = (gt2 * sigtab[as_type<ushort>(gt2)]) * T(u2);
    }
  }
  const float g = simd_sum(ag[r]);
  const float u = simd_sum(au[r]);
  if (lane == 0) {
    const T gt = T(g);
    y[size_t(combo) * N + row0 + r] = (gt * sigtab[as_type<ushort>(gt)]) * T(u);
  }
}
