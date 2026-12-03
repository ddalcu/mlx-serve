const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
constexpr int EPT = D / 32;
constexpr int VPW = 32 / BITS;
constexpr int KQ_D = D / VPW;
constexpr int KS_D = D / GS;
constexpr uint MASK_BITS = (1u << BITS) - 1u;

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
const long cap = (long)meta[7 + 2 * bb + 1];

const device uint* kq_slot = bb == 0 ? kq0 : bb == 1 ? kq1 : bb == 2 ? kq2 : kq3;
const device T* ksc_slot = bb == 0 ? ksc0 : bb == 1 ? ksc1 : bb == 2 ? ksc2 : ksc3;
const device T* kbi_slot = bb == 0 ? kbi0 : bb == 1 ? kbi1 : bb == 2 ? kbi2 : kbi3;
const device uint* vq_slot = bb == 0 ? vq0 : bb == 1 ? vq1 : bb == 2 ? vq2 : vq3;
const device T* vsc_slot = bb == 0 ? vsc0 : bb == 1 ? vsc1 : bb == 2 ? vsc2 : vsc3;
const device T* vbi_slot = bb == 0 ? vbi0 : bb == 1 ? vbi1 : bb == 2 ? vbi2 : vbi3;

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
    const long q_off = ((long)bb * hq + qh) * D + int(lane) * EPT;
    for (int i = 0; i < EPT; ++i) q_reg[r][i] = float(q[q_off + i]) * scale;
  } else {
    for (int i = 0; i < EPT; ++i) q_reg[r][i] = 0.0f;
  }
}

const device uint* kq_row = kq_slot + ((long)hk * cap + s0) * KQ_D;
const device T* ks_row = ksc_slot + ((long)hk * cap + s0) * KS_D;
const device T* kb_row = kbi_slot + ((long)hk * cap + s0) * KS_D;
const device uint* vq_row = vq_slot + ((long)hk * cap + s0) * KQ_D;
const device T* vs_row = vsc_slot + ((long)hk * cap + s0) * KS_D;
const device T* vb_row = vbi_slot + ((long)hk * cap + s0) * KS_D;

const int e0 = int(lane) * EPT;
const int g0 = e0 / GS;
const int w0 = e0 / VPW;
const int sh0 = (e0 % VPW) * BITS;

for (int t = s0; t < s1; ++t) {
  float kr[EPT];
  float vr[EPT];
  const float ksc = float(ks_row[g0]);
  const float kbi = float(kb_row[g0]);
  const float vsc = float(vs_row[g0]);
  const float vbi = float(vb_row[g0]);
  if (EPT <= VPW) {
    uint kw = kq_row[w0] >> sh0;
    uint vw = vq_row[w0] >> sh0;
    for (int i = 0; i < EPT; ++i) {
      kr[i] = float(kw & MASK_BITS) * ksc + kbi;
      vr[i] = float(vw & MASK_BITS) * vsc + vbi;
      kw >>= BITS;
      vw >>= BITS;
    }
  } else {
    constexpr int NW = EPT / VPW;
    for (int wd = 0; wd < NW; ++wd) {
      uint kw = kq_row[w0 + wd];
      uint vw = vq_row[w0 + wd];
      for (int b = 0; b < VPW; ++b) {
        kr[wd * VPW + b] = float(kw & MASK_BITS) * ksc + kbi;
        vr[wd * VPW + b] = float(vw & MASK_BITS) * vsc + vbi;
        kw >>= BITS;
        vw >>= BITS;
      }
    }
  }
  kq_row += KQ_D;
  ks_row += KS_D;
  kb_row += KS_D;
  vq_row += KQ_D;
  vs_row += KS_D;
  vb_row += KS_D;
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
  const long out_slot = (long)w * hq + qh;
  if (lane == 0) {
    pml[out_slot * 2] = m[r];
    pml[out_slot * 2 + 1] = l[r];
  }
  for (int i = 0; i < EPT; ++i) pacc[out_slot * D + int(lane) * EPT + i] = o_reg[r][i];
}
