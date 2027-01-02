// attn_qk_sg.metal with the query heads read in two parts: q [L, H, D] unroped for every 64-deep
// step but the last, and qt [L, H, 64] (the roped last 64 channels, rope_tail_only.metal) for the last.
// The same scores as attn_qk_sg on the same operands.
constexpr int KT = 64;
constexpr int DK = 64;
const int l = int(threadgroup_position_in_grid.y);
const int kt = int(threadgroup_position_in_grid.x);
const int wp = meta[0], W = meta[1], Wk = meta[2], K = meta[3];
const int H = q_shape[1];
const int D = q_shape[2];
const int NK = W + K;
const uint lid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int kk = int(lid >> 1);
const int part = int(lid & 1);
const int c = kt * KT + kk;
const device T* krow;
bool live;
if (c < W) {
  const int r = wp + l - (W - 1) + c;
  live = r >= 0 && r < Wk;
  krow = (const device T*)(kw + size_t(max(r, 0)) * D);
} else {
  const int r = picks[size_t(l) * K + (c - W)];
  live = r >= 0;
  krow = (const device T*)(comp + size_t(max(r, 0)) * D);
}
uint4 reg[4];
auto fetch = [&](int ds) {
  const device uint4* src = (const device uint4*)(krow + ds * DK + part * 32);
#pragma clang loop unroll(full)
  for (int i = 0; i < 4; i++) reg[i] = live ? src[i] : uint4(0);
};
alignas(16) threadgroup T Ks[2][KT * DK];
auto store = [&](int buf) {
  threadgroup uint4* dst = (threadgroup uint4*)(&Ks[buf][0] + kk * DK + part * 32);
#pragma clang loop unroll(full)
  for (int i = 0; i < 4; i++) dst[i] = reg[i];
};
const int hbase = int(sg) * HS;
metal::simdgroup_matrix<float, 8, 8> acc[2][8];
#pragma clang loop unroll(full)
for (int r = 0; r < 2; ++r)
#pragma clang loop unroll(full)
  for (int q = 0; q < 8; ++q) acc[r][q] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
const int steps = D / DK;
fetch(0);
store(0);
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int ds = 0; ds < steps; ++ds) {
  const int buf = ds & 1;
  const bool more = ds + 1 < steps;
  if (more) fetch(ds + 1);
  const bool last = ds + 1 == steps;
#pragma clang loop unroll(full)
  for (int d8 = 0; d8 < DK; d8 += 8) {
    metal::simdgroup_matrix<T, 8, 8> a[2], b[8];
    if (last) {
      metal::simdgroup_load(a[0], (const device T*)(qt + (size_t(l) * H + hbase) * 64 + d8), 64);
      metal::simdgroup_load(a[1], (const device T*)(qt + (size_t(l) * H + hbase + 8) * 64 + d8), 64);
    } else {
      metal::simdgroup_load(a[0], (const device T*)(q + (size_t(l) * H + hbase) * D + ds * DK + d8), D);
      metal::simdgroup_load(a[1], (const device T*)(q + (size_t(l) * H + hbase + 8) * D + ds * DK + d8), D);
    }
#pragma clang loop unroll(full)
    for (int q = 0; q < 8; ++q)
      metal::simdgroup_load(b[q], &Ks[buf][0] + (q * 8) * DK + d8, DK, metal::ulong2(0, 0), true);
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
#pragma clang loop unroll(full)
for (int r = 0; r < 2; ++r)
#pragma clang loop unroll(full)
  for (int q = 0; q < 8; ++q) {
    metal::simdgroup_store(acc[r][q], &red[sg][0], 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
    for (int e = int(lane); e < 64; e += 32) {
      const int row = e >> 3, col = e & 7;
      const int h = hbase + r * 8 + row;
      const int k = kt * KT + q * 8 + col;
      s[(size_t(l) * H + h) * NK + k] = red[sg][e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
