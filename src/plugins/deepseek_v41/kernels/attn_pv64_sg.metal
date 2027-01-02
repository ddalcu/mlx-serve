// Non-NAX gather attention PV: one threadgroup handles query row l and output columns
// [dt * 64, dt * 64 + 64) of all H heads. The probabilities p [L, H, NK] (bfloat16) are
// applied to the same keys attn_qk read (now as values), 32 keys staged in threadgroup memory at
// a time; four simdgroups each cover HS = 16 heads (2 x 8) x 8 output blocks (64 dims) on 8x8
// simdgroup matrix ops, accumulating in f32. GROUPED: the last RD channels leave inverse-roped
// at position meta[6] + l and the heads land as attnOut's grouped projection reads them,
// [G, L, H / G * D]; else [L, H, D] as summed.
constexpr int KS = 32;
constexpr int DT = 64;
const int l = int(threadgroup_position_in_grid.y);
const int dt = int(threadgroup_position_in_grid.x);
const int wp = meta[0], W = meta[1], Wk = meta[2], K = meta[3];
const int H = meta[4];
const int D = meta[5];
const int NK = W + K;
const uint lid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int kk = int(lid >> 2);
const int part = int(lid & 3);
alignas(16) threadgroup T Vs[2][KS * DT];
uint4 reg[2];
auto fetch = [&](int ks) {
  const int c = ks * KS + kk;
  const device T* vrow;
  bool live;
  if (c < W) {
    const int r = wp + l - (W - 1) + c;
    live = r >= 0 && r < Wk;
    vrow = (const device T*)(kw + size_t(max(r, 0)) * D);
  } else {
    const int r = picks[size_t(l) * K + (c - W)];
    live = r >= 0;
    vrow = (const device T*)(comp + size_t(max(r, 0)) * D);
  }
  const device uint4* src = (const device uint4*)(vrow + dt * DT + part * 16);
#pragma clang loop unroll(full)
  for (int i = 0; i < 2; i++) reg[i] = live ? src[i] : uint4(0);
};
auto store = [&](int buf) {
  threadgroup uint4* dst = (threadgroup uint4*)(&Vs[buf][0] + kk * DT + part * 16);
#pragma clang loop unroll(full)
  for (int i = 0; i < 2; i++) dst[i] = reg[i];
};
const int hbase = int(sg) * HS;
const device T* P = (const device T*)p;
metal::simdgroup_matrix<float, 8, 8> acc[2][8];
#pragma clang loop unroll(full)
for (int r = 0; r < 2; ++r)
#pragma clang loop unroll(full)
  for (int q = 0; q < 8; ++q) acc[r][q] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
const int steps = NK / KS;
fetch(0);
store(0);
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int ks = 0; ks < steps; ++ks) {
  const int buf = ks & 1;
  const bool more = ks + 1 < steps;
  if (more) fetch(ks + 1);
#pragma clang loop unroll(full)
  for (int k8 = 0; k8 < KS; k8 += 8) {
    metal::simdgroup_matrix<T, 8, 8> a[2], b[8];
    metal::simdgroup_load(a[0], P + (size_t(l) * H + hbase) * NK + ks * KS + k8, NK);
    metal::simdgroup_load(a[1], P + (size_t(l) * H + hbase + 8) * NK + ks * KS + k8, NK);
#pragma clang loop unroll(full)
    for (int q = 0; q < 8; ++q)
      metal::simdgroup_load(b[q], &Vs[buf][0] + k8 * DT + q * 8, DT);
#pragma clang loop unroll(full)
    for (int r = 0; r < 2; ++r)
#pragma clang loop unroll(full)
      for (int q = 0; q < 8; ++q)
        metal::simdgroup_multiply_accumulate(acc[r][q], a[r], b[q], acc[r][q]);
  }
  if (more) store(buf ^ 1);
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
alignas(16) threadgroup float red[4][64];
const float pos = float(meta[6] + l);
const int head = D - RD;
#pragma clang loop unroll(full)
for (int r = 0; r < 2; ++r)
#pragma clang loop unroll(full)
  for (int q = 0; q < 8; ++q) {
    metal::simdgroup_store(acc[r][q], &red[sg][0], 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int row = int(lane) >> 2;
    const int pc = int(lane) & 3;
    const int h = hbase + r * 8 + row;
    const int d = dt * DT + q * 8 + pc * 2;
    float a = red[sg][row * 8 + pc * 2];
    float b = red[sg][row * 8 + pc * 2 + 1];
    if (GROUPED) {
      if (d >= head) {
        const float theta = pos * (1.0f / periods[(d - head) / 2]);
        const float cs = metal::fast::cos(theta), sn = metal::fast::sin(theta);
        const float ra = a * cs - b * sn;
        b = a * sn + b * cs;
        a = ra;
      }
      const int L = meta[7], G = meta[8];
      const int hg = H / G;
      device OT* dst = o + ((size_t(h / hg) * L + l) * size_t(hg * D)) + size_t(h % hg) * D + d;
      *(device vec<OT, 2>*)dst = vec<OT, 2>(OT(a), OT(b));
    } else {
      device OT* dst = o + (size_t(l) * H + h) * D + d;
      *(device vec<OT, 2>*)dst = vec<OT, 2>(OT(a), OT(b));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
