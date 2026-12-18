// Adapted from Sushi, MIT. Copyright (c) 2026 Theinruj Toranavikrai and David Dalcu.
const int K = x_shape[1];
const int KG = K >> 6;
const uint simd_lid = thread_index_in_simdgroup;
const int k = int(thread_position_in_grid.x) * 8;
const int row = int(thread_position_in_grid.y);
const bool valid = k < K;
const int64_t offset = int64_t(row) * K + k;
const vec<bfloat, 8> v = (valid && row < x_shape[0])
    ? *(const device vec<bfloat, 8>*)(x + offset)
    : vec<bfloat, 8>(0);
float fv_arr[8];
bool tiny_grp = false;
bool nan_grp = false;
bool finite_grp = false;
float amax = 0.0f;
uint max_ab = 0u;
int has_nan = 0;
ushort raw_b[8];
#pragma clang loop unroll(full)
for (short j = 0; j < 8; j++) {
  const ushort b = as_type<ushort>(v[j]);
  raw_b[j] = b;
  const uint ab = uint(b & 0x7FFFu);
  has_nan |= int(ab > 0x7F80u);
  max_ab = max(max_ab, ab);
}
max_ab = max(max_ab, simd_shuffle_xor(max_ab, ushort(1)));
has_nan |= simd_shuffle_xor(has_nan, ushort(1));
max_ab = max(max_ab, simd_shuffle_xor(max_ab, ushort(2)));
has_nan |= simd_shuffle_xor(has_nan, ushort(2));
max_ab = max(max_ab, simd_shuffle_xor(max_ab, ushort(4)));
has_nan |= simd_shuffle_xor(has_nan, ushort(4));
nan_grp = has_nan != 0;
finite_grp = !nan_grp && (max_ab < 0x7F80u);
tiny_grp = finite_grp && (max_ab > 0u) && (max_ab < 0x0E00u);
// A negative scale flags a tiny group rescaled by 2^64 to survive FTZ.
if (tiny_grp) {
  amax = (max_ab < 0x0080u)
      ? (as_type<float>(0x1D000000u) * float(max_ab))
      : as_type<float>((max_ab + 0x2000u) << 16);
  #pragma clang loop unroll(full)
  for (short j = 0; j < 8; j++) {
    const ushort b = raw_b[j];
    const uint ab = uint(b & 0x7FFFu);
    const uint sign32 = uint(b & 0x8000u) << 16;
    fv_arr[j] = (ab < 0x0080u)
        ? (as_type<float>(sign32 | 0x1D000000u) * float(ab))
        : as_type<float>((uint(b) + 0x2000u) << 16);
  }
} else {
  amax = (max_ab == 0u) ? 0.0f : as_type<float>(max_ab << 16);
  #pragma clang loop unroll(full)
  for (short j = 0; j < 8; j++) {
    fv_arr[j] = float(v[j]);
  }
}
const float inv = (finite_grp && amax > 0.0f) ? (127.0f / amax) : 0.0f;
char4 lo, hi;
int qsum = 0;
if (finite_grp) {
  #pragma clang loop unroll(full)
  for (short j = 0; j < 4; j++) {
    const int q0 = clamp(int(rint(fv_arr[j] * inv)), -127, 127);
    const int q1 = clamp(int(rint(fv_arr[4 + j] * inv)), -127, 127);
    lo[j] = static_cast<char>(q0);
    hi[j] = static_cast<char>(q1);
    qsum += q0 + q1;
  }
} else {
  #pragma clang loop unroll(full)
  for (short j = 0; j < 4; j++) {
    const float f0 = fv_arr[j];
    const float f1 = fv_arr[4 + j];
    const int q0 = nan_grp ? 0 : (isinf(f0) ? (f0 > 0.0f ? 127 : -127) : 0);
    const int q1 = nan_grp ? 0 : (isinf(f1) ? (f1 > 0.0f ? 127 : -127) : 0);
    lo[j] = static_cast<char>(q0);
    hi[j] = static_cast<char>(q1);
    qsum += q0 + q1;
  }
}
qsum += simd_shuffle_xor(qsum, ushort(1));
qsum += simd_shuffle_xor(qsum, ushort(2));
qsum += simd_shuffle_xor(qsum, ushort(4));
if (!valid) return;
((device uint2*)xq)[offset / 8] = uint2(as_type<uint>(lo), as_type<uint>(hi));
const uint lane_mask = 7u;
if ((simd_lid & lane_mask) == 0u) {
  const float scale = nan_grp ? NAN : (tiny_grp ? -(amax / 127.0f) : (amax / 127.0f));
  const float qsum_f = nan_grp ? NAN : float(qsum);
  const int g = k >> 6;
  device float* row_xs = xs + int64_t(row) * (2 * KG);
  row_xs[g] = scale;
  row_xs[KG + g] = qsum_f;
}
