// M3+ simdgroup_matrix port of attn_pv at DT = 64 output columns per threadgroup (KS = 32 keys per step).
// Keeps the exact grouped-store anchor statement so GatherAttn.RingTwins.headsTwin derives cleanly.
constexpr int KS = 32;
constexpr int DT = 64;
constexpr int NH = HS / 8;
constexpr int H = HS * 4;
alignas(16) threadgroup PT Vs[2][KS * DT];
const int l = int(threadgroup_position_in_grid.y);
const int dt = int(threadgroup_position_in_grid.x);
const int wp = meta[0], W = meta[1], Wk = meta[2], K = meta[3];
const int D = meta[5];
const int NK = W + K;
const uint lid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int kk = int(lid >> 2);
const int part = int(lid & 3);
PT reg[16];
auto fetch = [&](int ks) {
  const int c = ks * KS + kk;
  const device T* vrow;
  bool live;
  if (c < W) {
    const int r = wp + l - (W - 1) + c;
    live = r >= 0 && r < Wk;
    vrow = kw + size_t(max(r, 0)) * D;
  } else {
    const int r = picks[size_t(l) * K + (c - W)];
    live = r >= 0;
    vrow = comp + size_t(max(r, 0)) * D;
  }
  const device T* src = vrow + dt * DT + part * 16;
#pragma clang loop unroll(full)
  for (int i = 0; i < 16; i++) reg[i] = live ? PT(float(src[i])) : PT(0.0f);
};
auto store = [&](int buf) {
  threadgroup PT* dst = Vs[buf] + kk * DT + part * 16;
#pragma clang loop unroll(full)
  for (int i = 0; i < 16; i++) dst[i] = reg[i];
};

metal::simdgroup_matrix<float, 8, 8> acc[NH][8];
#pragma clang loop unroll(full)
for (int h8 = 0; h8 < NH; ++h8)
#pragma clang loop unroll(full)
  for (int d8 = 0; d8 < 8; ++d8)
    acc[h8][d8] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

const int steps = NK / KS;
const int head0 = int(sg) * HS;
fetch(0);
store(0);
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int ks = 0; ks < steps; ks++) {
  const int buf = ks & 1;
  const bool more = ks + 1 < steps;
  if (more) fetch(ks + 1);
  const device PT* p_base = p + (size_t(l) * H + head0) * size_t(NK) + ks * KS;
#pragma clang loop unroll(full)
  for (int k8 = 0; k8 < 4; ++k8) {
    metal::simdgroup_matrix<PT, 8, 8> pf[NH];
#pragma clang loop unroll(full)
    for (int h8 = 0; h8 < NH; ++h8)
      metal::simdgroup_load(pf[h8], p_base + size_t(h8 * 8) * size_t(NK) + k8 * 8, ulong(NK));
#pragma clang loop unroll(full)
    for (int d8 = 0; d8 < 8; ++d8) {
      metal::simdgroup_matrix<PT, 8, 8> vf;
      metal::simdgroup_load(vf, Vs[buf] + (k8 * 8) * DT + d8 * 8, ulong(DT));
#pragma clang loop unroll(full)
      for (int h8 = 0; h8 < NH; ++h8)
        metal::simdgroup_multiply_accumulate(acc[h8][d8], pf[h8], vf, acc[h8][d8]);
    }
  }
  if (more) store(buf ^ 1);
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

threadgroup float* sout = ((threadgroup float*)Vs) + sg * (8 * DT);
if (GROUPED) {
  const int L = meta[7], G = meta[8];
  auto store_heads = [&](int hg, bool rotate) {
    const float pos = float(meta[6] + l);
    const int head = D - RD;
    for (int h8 = 0; h8 < NH; ++h8) {
#pragma clang loop unroll(full)
      for (int d8 = 0; d8 < 8; ++d8)
        metal::simdgroup_store(acc[h8][d8], sout + d8 * 8, ulong(DT));
      metal::simdgroup_barrier(mem_flags::mem_threadgroup);
      for (uint idx = lane; idx < uint(8 * (DT / 2)); idx += 32u) {
        const int rh = int(idx) / (DT / 2);
        const int pair = int(idx) % (DT / 2);
        const int d = dt * DT + pair * 2;
        const int h = head0 + h8 * 8 + rh;
        float a = sout[rh * DT + pair * 2], b = sout[rh * DT + pair * 2 + 1];
        if (rotate && d >= head) {
          const float theta = pos * (1.0f / periods[(d - head) / 2]);
          const float cs = metal::fast::cos(theta), sn = metal::fast::sin(theta);
          const float ra = a * cs - b * sn;
          b = a * sn + b * cs;
          a = ra;
        }
    device OT* dst = o + (size_t(h / hg) * L + l) * size_t(hg * D) + size_t(h % hg) * D + d;
        *(device vec<OT, 2>*)dst = vec<OT, 2>(OT(a), OT(b));
      }
      metal::simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  };
  if ((dt + 1) * DT <= D - RD) store_heads(H / G, false);
  else store_heads(H / G, true);
} else {
  for (int h8 = 0; h8 < NH; ++h8) {
#pragma clang loop unroll(full)
    for (int d8 = 0; d8 < 8; ++d8)
      metal::simdgroup_store(acc[h8][d8], sout + d8 * 8, ulong(DT));
    metal::simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = lane; idx < uint(8 * (DT / 2)); idx += 32u) {
      const int rh = int(idx) / (DT / 2);
      const int pair = int(idx) % (DT / 2);
      const int d = dt * DT + pair * 2;
      const int h = head0 + h8 * 8 + rh;
      const float a = sout[rh * DT + pair * 2], b = sout[rh * DT + pair * 2 + 1];
      *(device vec<OT, 2>*)(o + (size_t(l) * H + h) * size_t(D) + d) = vec<OT, 2>(OT(a), OT(b));
    }
    metal::simdgroup_barrier(mem_flags::mem_threadgroup);
  }
}
