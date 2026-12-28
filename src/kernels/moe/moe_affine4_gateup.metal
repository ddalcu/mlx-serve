const uint lane = thread_index_in_simdgroup;
const int row0 = int(thread_position_in_grid.y) * ROWS;
const uint combo = thread_position_in_grid.z;
constexpr uint SLOTS = uint(TOPK + SE);
const uint tok = combo / SLOTS;
const uint e = combo % SLOTS;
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
float ag[ROWS] = {0.0f};
float au[ROWS] = {0.0f};
for (int k = 0; k < K; k += 512) {
  const int kk = k + int(lane) * 16;
  if (kk < K) {
    float xr[16];
    float xs = 0.0f;
    for (int i = 0; i < 16; ++i) { xr[i] = float(xt[kk + i]); xs += xr[i]; }
    const int gi = kk / GS;
    for (int r = 0; r < ROWS; ++r) {
      const size_t sg = (row + r) * (sh ? SKG : KG) + (sh ? kk / SGS : gi);
      const size_t c = (row + r) * KW2 + kk / 16;
      const float dg = sh ? mlxserve_aff_dot16<SBITS>(gw, c, xr) : mlxserve_aff_dot16<BITS>(gw, c, xr);
      const float du = sh ? mlxserve_aff_dot16<SBITS>(uw, c, xr) : mlxserve_aff_dot16<BITS>(uw, c, xr);
      ag[r] += float(gsc[sg]) * dg + float(gbi[sg]) * xs;
      au[r] += float(usc[sg]) * du + float(ubi[sg]) * xs;
    }
  }
}
for (int r = 0; r < ROWS; ++r) {
  const float g = simd_sum(ag[r]);
  const float u = simd_sum(au[r]);
  if (lane == 0) {
    const T gt = T(g);
    y[size_t(combo) * N + row0 + r] = (gt * sigtab[as_type<ushort>(gt)]) * T(u);
  }
}