// M3+ simdgroup_matrix port of attn_qk_t.metal: reads unroped `q` [L, H, D] for the first steps - 1 blocks
// of 64 channels and roped `qt` [L, H, 64] for the final 64-channel block.
constexpr int KT = 64;
constexpr int DK = 64;
constexpr int NH = HS / 8;
constexpr int H = 4 * HS;
threadgroup T Ks[2][KT * DK];
const int l = int(threadgroup_position_in_grid.y);
const int kt = int(threadgroup_position_in_grid.x);
const int wp = meta[0], W = meta[1], Wk = meta[2], K = meta[3], D = meta[5];
const int NK = W + K;
const uint lid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const int kk = int(lid >> 1);
const int part = int(lid & 1);
const int c = kt * KT + kk;
const device T* krow;
bool live;
if (c < W) {
  const int r = wp + l - (W - 1) + c;
  live = r >= 0 && r < Wk;
  krow = kw + size_t(max(r, 0)) * D;
} else {
  const int r = picks[size_t(l) * K + (c - W)];
  live = r >= 0;
  krow = comp + size_t(max(r, 0)) * D;
}
uint4 reg[4];
auto fetch = [&](int ds) {
  const device uint4* src = (const device uint4*)(krow + ds * DK + part * 32);
#pragma clang loop unroll(full)
  for (int i = 0; i < 4; i++) reg[i] = live ? src[i] : uint4(0);
};
auto store = [&](int buf) {
  threadgroup uint4* dst = (threadgroup uint4*)(Ks[buf] + kk * DK + part * 32);
#pragma clang loop unroll(full)
  for (int i = 0; i < 4; i++) dst[i] = reg[i];
};
metal::simdgroup_matrix<float, 8, 8> acc[NH][8];
#pragma clang loop unroll(full)
for (int h8 = 0; h8 < NH; ++h8)
#pragma clang loop unroll(full)
  for (int kt8 = 0; kt8 < 8; ++kt8)
    acc[h8][kt8] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

const int steps = D / DK;
const int head0 = int(sg) * HS;
fetch(0);
store(0);
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int ds = 0; ds + 1 < steps; ds++) {
  const int buf = ds & 1;
  fetch(ds + 1);
  const device T* q_base = q + (size_t(l) * H + head0) * size_t(D) + ds * DK;
#pragma clang loop unroll(full)
  for (int k8 = 0; k8 < 8; ++k8) {
    metal::simdgroup_matrix<T, 8, 8> qf[NH];
#pragma clang loop unroll(full)
    for (int h8 = 0; h8 < NH; ++h8)
      metal::simdgroup_load(qf[h8], q_base + size_t(h8 * 8) * size_t(D) + k8 * 8, ulong(D));
#pragma clang loop unroll(full)
    for (int kt8 = 0; kt8 < 8; ++kt8) {
      metal::simdgroup_matrix<T, 8, 8> kf;
      metal::simdgroup_load(kf, Ks[buf] + (kt8 * 8) * DK + k8 * 8, ulong(DK), ulong2(0, 0), true);
#pragma clang loop unroll(full)
      for (int h8 = 0; h8 < NH; ++h8)
        metal::simdgroup_multiply_accumulate(acc[h8][kt8], qf[h8], kf, acc[h8][kt8]);
    }
  }
  store(buf ^ 1);
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
{
  const int buf = (steps - 1) & 1;
  const device T* qt_base = qt + (size_t(l) * H + head0) * size_t(DK);
#pragma clang loop unroll(full)
  for (int k8 = 0; k8 < 8; ++k8) {
    metal::simdgroup_matrix<T, 8, 8> qf[NH];
#pragma clang loop unroll(full)
    for (int h8 = 0; h8 < NH; ++h8)
      metal::simdgroup_load(qf[h8], qt_base + size_t(h8 * 8) * size_t(DK) + k8 * 8, ulong(DK));
#pragma clang loop unroll(full)
    for (int kt8 = 0; kt8 < 8; ++kt8) {
      metal::simdgroup_matrix<T, 8, 8> kf;
      metal::simdgroup_load(kf, Ks[buf] + (kt8 * 8) * DK + k8 * 8, ulong(DK), ulong2(0, 0), true);
#pragma clang loop unroll(full)
      for (int h8 = 0; h8 < NH; ++h8)
        metal::simdgroup_multiply_accumulate(acc[h8][kt8], qf[h8], kf, acc[h8][kt8]);
    }
  }
}
device float* s_base = s + (size_t(l) * H + head0) * size_t(NK) + kt * KT;
#pragma clang loop unroll(full)
for (int h8 = 0; h8 < NH; ++h8)
#pragma clang loop unroll(full)
  for (int kt8 = 0; kt8 < 8; ++kt8)
    metal::simdgroup_store(acc[h8][kt8], s_base + size_t(h8 * 8) * size_t(NK) + kt8 * 8, ulong(NK));
