const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
constexpr int EPT = D / 32;
constexpr int KQ_D = D / 4;
constexpr int KS_D = D / GS;
constexpr int NW = EPT / 4;

const int total_work = meta[0];
const int hq = meta[1];
const int gqa = meta[3];
const float scale = as_type<float>(meta[4]);
const int work_off = meta[6];

const int w = int(threadgroup_position_in_grid.x);
const int hk = int(threadgroup_position_in_grid.y);
if (w >= total_work) return;

const int mbase = work_off + 3 * w;
const int bb = meta[mbase];
const int s0 = meta[mbase + 1];
const int s1 = meta[mbase + 2];
const size_t cap = (size_t)meta[7 + 2 * bb + 1];

const device uint* kq_slot =
    bb == 0 ? kq0 : bb == 1 ? kq1 : bb == 2 ? kq2 : bb == 3 ? kq3 : bb == 4 ? kq4 : kq5;
const device half* ksc_slot =
    bb == 0 ? ksc0 : bb == 1 ? ksc1 : bb == 2 ? ksc2 : bb == 3 ? ksc3 : bb == 4 ? ksc4 : ksc5;
const device uint* vq_slot =
    bb == 0 ? vq0 : bb == 1 ? vq1 : bb == 2 ? vq2 : bb == 3 ? vq3 : bb == 4 ? vq4 : vq5;
const device half* vsc_slot =
    bb == 0 ? vsc0 : bb == 1 ? vsc1 : bb == 2 ? vsc2 : bb == 3 ? vsc3 : bb == 4 ? vsc4 : vsc5;

float q_reg[R][EPT];
float o_reg[R][EPT];
float m[R];
float l[R];

for (int r = 0; r < R; ++r) {
  m[r] = -INFINITY;
  l[r] = 0.0f;
  for (int i = 0; i < EPT; ++i) o_reg[r][i] = 0.0f;
  const int gi = int(sg) + r * NSG;
  if (gi < gqa) {
    const int qh = hk * gqa + gi;
    const size_t q_off = ((size_t)bb * (size_t)hq + (size_t)qh) * (size_t)D + (size_t)(int(lane) * EPT);
    for (int i = 0; i < EPT; ++i) q_reg[r][i] = float(q[q_off + (size_t)i]) * scale;
  } else {
    for (int i = 0; i < EPT; ++i) q_reg[r][i] = 0.0f;
  }
}

const size_t row0 = (size_t)hk * cap + (size_t)s0;
const device uint* kq_row = kq_slot + row0 * (size_t)KQ_D;
const device half* ks_row = ksc_slot + row0 * (size_t)KS_D;
const device uint* vq_row = vq_slot + row0 * (size_t)KQ_D;
const device half* vs_row = vsc_slot + row0 * (size_t)KS_D;

// For D in {128, 256} and GS = 16, EPT in {4, 8} stays within one GS-16 group per lane.
const int e0 = int(lane) * EPT;
const int g0 = e0 / GS;
const int w0 = e0 >> 2;

for (int t = s0; t < s1; ++t) {
  float kr[EPT];
  float vr[EPT];
  const float ks_raw = float(ks_row[g0]);
  const float vs_raw = float(vs_row[g0]);
  const float ksc = metal::isfinite(ks_raw) ? ks_raw : 0.0f;
  const float vsc = metal::isfinite(vs_raw) ? vs_raw : 0.0f;
  for (int wd = 0; wd < NW; ++wd) {
    const char4 k4 = as_type<char4>(kq_row[w0 + wd]);
    const char4 v4 = as_type<char4>(vq_row[w0 + wd]);
    const int base = wd * 4;
    kr[base + 0] = float(k4.x) * ksc;
    kr[base + 1] = float(k4.y) * ksc;
    kr[base + 2] = float(k4.z) * ksc;
    kr[base + 3] = float(k4.w) * ksc;
    vr[base + 0] = float(v4.x) * vsc;
    vr[base + 1] = float(v4.y) * vsc;
    vr[base + 2] = float(v4.z) * vsc;
    vr[base + 3] = float(v4.w) * vsc;
  }
  kq_row += KQ_D;
  ks_row += KS_D;
  vq_row += KQ_D;
  vs_row += KS_D;
  for (int r = 0; r < R; ++r) {
    const int gi = int(sg) + r * NSG;
    if (gi < gqa) {
      float d = 0.0f;
      for (int i = 0; i < EPT; ++i) d = fma(q_reg[r][i], kr[i], d);
      const float sc = simd_sum(d);
      const float mn = metal::max(m[r], sc);
      const float a = (mn == -INFINITY) ? 1.0f : metal::exp(m[r] - mn);
      const float b = (sc == -INFINITY) ? 0.0f : metal::exp(sc - mn);
      l[r] = l[r] * a + b;
      for (int i = 0; i < EPT; ++i) o_reg[r][i] = fma(b, vr[i], o_reg[r][i] * a);
      m[r] = mn;
    }
  }
}

for (int r = 0; r < R; ++r) {
  const int gi = int(sg) + r * NSG;
  if (gi >= gqa) break;
  const int qh = hk * gqa + gi;
  const size_t out_slot = (size_t)w * (size_t)hq + (size_t)qh;
  if (lane == 0) {
    pml[out_slot * 2] = m[r];
    pml[out_slot * 2 + 1] = l[r];
  }
  for (int i = 0; i < EPT; ++i) pacc[out_slot * (size_t)D + (size_t)(int(lane) * EPT + i)] = o_reg[r][i];
}
