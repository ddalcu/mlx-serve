constexpr int BD = 256;
const int d = int(thread_index_in_threadgroup);
const int s = int(threadgroup_position_in_grid.y);
const int hq = int(threadgroup_position_in_grid.z);
const int qL = pacc_shape[1];
const int NS = pacc_shape[2];
const long pbase = ((long)hq * (long)qL + (long)s) * NS;

// Only the maximum can use a parallel reduction. Fold the partial sums in split order.
float M = -INFINITY;
for (int j = int(thread_index_in_simdgroup); j < NS; j += 32) {
  if (pml[(pbase + j) * 2 + 1] > 0.0f) M = metal::max(M, pml[(pbase + j) * 2]);
}
M = simd_max(M);
float Z = 0.0f;
float acc = 0.0f;
#pragma unroll 8
for (int j = 0; j < NS; ++j) {
  const float lj = pml[(pbase + j) * 2 + 1];
  const bool live = !(lj <= 0.0f);
  const float w = metal::exp2(pml[(pbase + j) * 2] - M);
  Z = metal::select(Z, Z + w * lj, live);
  acc = metal::select(acc, acc + w * pacc[(pbase + j) * BD + d], live);
}
out[((long)hq * (long)qL + (long)s) * BD + d] = T(acc / Z);
