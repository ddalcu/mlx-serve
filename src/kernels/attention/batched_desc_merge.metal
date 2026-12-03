const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
constexpr int NSG_M = 4;
constexpr int EPT = D / 32;

const int n_total = meta[0];
const int hq = meta[1];

const int row = int(threadgroup_position_in_grid.y);
const int slot = int(threadgroup_position_in_grid.z);
if (slot >= n_total) return;

const int sb = 2 + 3 * slot;
const int ch = meta[sb];
const int w_start = meta[sb + 1];
const int w_count = meta[sb + 2];

const device float* pa =
    ch == 0 ? pacc0 : ch == 1 ? pacc1 : ch == 2 ? pacc2 : pacc3;
const device float* pm =
    ch == 0 ? pml0 : ch == 1 ? pml1 : ch == 2 ? pml2 : pml3;

const long out_base = ((long)slot * hq + row) * D + int(lane) * EPT;
if (w_count == 1) {
  if (sg == 0) {
    const long idx = (long)w_start * hq + row;
    const float lsum = pm[idx * 2 + 1];
    const device float* pr = pa + idx * D + int(lane) * EPT;
    for (int i = 0; i < EPT; ++i) out[out_base + i] = T(pr[i] / lsum);
  }
  return;
}

float my_m = -INFINITY;
for (int j = int(sg); j < w_count; j += NSG_M) {
  const long idx = (long)(w_start + j) * hq + row;
  my_m = metal::max(my_m, pm[idx * 2]);
}

threadgroup float ml_tg[2 * NSG_M];
if (lane == 0) ml_tg[sg] = my_m;
threadgroup_barrier(mem_flags::mem_threadgroup);

float mx = -INFINITY;
for (int s_i = 0; s_i < NSG_M; ++s_i) mx = metal::max(mx, ml_tg[s_i]);

float lsum = 0.0f;
float acc[EPT];
for (int i = 0; i < EPT; ++i) acc[i] = 0.0f;
for (int j = int(sg); j < w_count; j += NSG_M) {
  const long idx = (long)(w_start + j) * hq + row;
  const float mj = pm[idx * 2];
  const float lj = pm[idx * 2 + 1];
  const float e = (lj != 0.0f) ? metal::exp(mj - mx) : 0.0f;
  lsum = fma(lj, e, lsum);
  const device float* pr = pa + idx * D + int(lane) * EPT;
  for (int i = 0; i < EPT; ++i) acc[i] = fma(pr[i], e, acc[i]);
}

threadgroup float o_tg[NSG_M * D];
if (lane == 0) ml_tg[NSG_M + sg] = lsum;
for (int i = 0; i < EPT; ++i) o_tg[int(sg) * D + int(lane) * EPT + i] = acc[i];
threadgroup_barrier(mem_flags::mem_threadgroup);

if (sg == 0) {
  float tot_l = 0.0f;
  for (int s_i = 0; s_i < NSG_M; ++s_i) tot_l += ml_tg[NSG_M + s_i];
  for (int i = 0; i < EPT; ++i) {
    float s_val = 0.0f;
    for (int s_i = 0; s_i < NSG_M; ++s_i) s_val += o_tg[s_i * D + int(lane) * EPT + i];
    out[out_base + i] = T(s_val / tot_l);
  }
}
