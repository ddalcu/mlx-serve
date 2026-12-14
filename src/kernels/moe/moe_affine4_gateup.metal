const uint lane = thread_index_in_simdgroup;
constexpr bool pair_routes = STRIPE > 1 && ROWS == 2 && SE == 0 && (BITS == 4 || BITS == 8);
const uint2 tile = aff_tile<N / ROWS, pair_routes ? 2 : STRIPE>(thread_position_in_grid, threads_per_grid.z);
int row0 = int(tile.x) * ROWS;
const uint combo = tile.y;
constexpr uint SLOTS = uint(TOPK + SE);
const uint tok = combo / SLOTS;
const uint e = combo % SLOTS;
// Two routes to one expert split the two columns between them. An unmatched route keeps both.
uint mate = combo;
if constexpr (pair_routes) {
  const uint count = threads_per_grid.z;
  uint rank = 0, prev = 0, next = count;
  for (uint j = lane; j < count; j += 32) {
    if (inds[j] != inds[combo]) continue;
    if (j < combo) { ++rank; prev = max(prev, j); }
    if (j > combo) next = min(next, j);
  }
  const uint odd = simd_sum(rank) & 1u;
  const uint other = odd ? simd_max(prev) : simd_min(next);
  if (other < count) mate = other;
  row0 += int(odd);
}
const int step = mate == combo ? 1 : 0;
constexpr int KW2 = K / 16;
constexpr int KG = K / GS;
const bool sh = int(e) >= TOPK;
const size_t row = sh ? size_t(int(e) - TOPK) * N + row0 : size_t(inds[size_t(tok) * TOPK + e]) * N + row0;
const device uint32_t* gw = sh ? sg_q : wg_q;
const device uint32_t* uw = sh ? su_q : wu_q;
const device T* gsc = sh ? sg_scales : g_scales;
const device T* gbi = sh ? sg_biases : g_biases;
const device T* usc = sh ? su_scales : u_scales;
const device T* ubi = sh ? su_biases : u_biases;
float ag[ROWS] = {0.0f};
float au[ROWS] = {0.0f};
// Keep the weight address constant across the two tokens of a shared expert.
auto project = [&](int stride, uint tok2) {
  for (int k = 0; k < K; k += 512) {
    const int kk = k + int(lane) * 16;
    if (kk < K) {
      const int gi = kk / GS;
      #pragma unroll
      for (int r = 0; r < ROWS; ++r) {
        const device T* xt = x + size_t(r == 0 ? tok : tok2) * K;
        float xr[16];
        float xs = 0.0f;
        for (int i = 0; i < 16; ++i) { xr[i] = float(xt[kk + i]); xs += xr[i]; }
        const size_t sg = (row + r * stride) * KG + gi;
        const size_t c = (row + r * stride) * KW2 + kk / 16;
        const float dg = mlxserve_aff_dot16<BITS>(gw, c, xr);
        const float du = mlxserve_aff_dot16<BITS>(uw, c, xr);
        ag[r] += float(gsc[sg]) * dg + float(gbi[sg]) * xs;
        au[r] += float(usc[sg]) * du + float(ubi[sg]) * xs;
      }
    }
  }
};
if constexpr (BITS != 4) project(step, mate / SLOTS);
else if (mate == combo) project(1, tok);
else project(0, mate / SLOTS);
for (int r = 0; r < ROWS; ++r) {
  const float g = simd_sum(ag[r]);
  const float u = simd_sum(au[r]);
  if (lane == 0) {
    const T gt = T(g);
    y[size_t(r == 0 ? combo : mate) * N + row0 + r * step] = (gt * sigtab[as_type<ushort>(gt)]) * T(u);
  }
}
