// One simdgroup per activation group. LIMIT < 0 gathers the input rows,
// otherwise x holds the two projections in gate-then-up order.
constexpr int V = GS / 32;
const uint lane = thread_index_in_simdgroup;
const uint row = threadgroup_position_in_grid.y;
const uint group = threadgroup_position_in_grid.x;
const uint K = x_shape[x_ndim - 1] / (LIMIT < 0 ? 1 : 2);
const bool live = row < uint(rmap_shape[0]);
const uint src = !live ? 0 : (LIMIT < 0 ? rmap[row] : row);
const uint start = group * GS + lane * V;
const device bfloat16_t* xr = x + size_t(src) * (LIMIT < 0 ? K : 2 * K) + start;
ushort bits[V];
uint peak = 0;
#pragma unroll
for (uint i = 0; i < V; ++i) {
  bfloat16_t a = live ? xr[i] : bfloat16_t(0);
  if constexpr (LIMIT >= 0) {
    bfloat16_t u = live ? xr[K + i] : bfloat16_t(0);
    if constexpr (LIMIT > 0) {
      a = a > LIMIT ? bfloat16_t(LIMIT) : a;
      u = u > LIMIT ? bfloat16_t(LIMIT) : (u < -LIMIT ? bfloat16_t(-LIMIT) : u);
    }
    a = bfloat16_t(float(bfloat16_t(bfloat16_t(a * sigtab[as_type<ushort>(a)]) * u)) * (live ? wt[row] : 0.0f));
  }
  bits[i] = as_type<ushort>(a);
  peak = max(peak, uint(bits[i] & 0x7fff));
}
peak = simd_max(peak);
// A negative scale tags groups lifted by 2^64 to keep subnormals out of
// floating-point arithmetic until the dot product has been accumulated.
const bool tiny = peak > 0 && peak < 0x0e00;
const float amax = tiny ? (peak < 128 ? float(peak) * 0x1p-69f : as_type<float>((peak + 0x2000u) << 16))
                        : as_type<float>(peak << 16);
const float inv = peak && peak < 0x7f80 ? 127.0f / amax : 0.0f;
int sum = 0;
#pragma unroll
for (uint i = 0; i < V; ++i) {
  const uint raw = bits[i];
  float v = as_type<float>(raw << 16);
  if (tiny) {
    const uint ab = raw & 0x7fffu;
    v = ab < 128 ? float(ab) * ((raw & 0x8000u) ? -0x1p-69f : 0x1p-69f)
                 : as_type<float>((raw + 0x2000u) << 16);
  }
  const int q = peak < 0x7f80 ? int(clamp(rint(v * inv), -127.0f, 127.0f))
      : (peak == 0x7f80 && (raw & 0x7fff) == 0x7f80 ? (raw == 0x7f80 ? 127 : -127) : 0);
  sum += q;
  // Match the byte order of the unpacked integer weight panel.
  uint p = start + i;
  if constexpr (BITS == 2) p = (p & ~15u) | ((p & 3) << 2) | ((p >> 2) & 3);
  if constexpr (BITS == 3) p = (p & ~31u) | ((p & 1) << 4) | ((p & 30) >> 1);
  xq[size_t(row) * K + p] = int8_t(q);
}
sum = simd_sum(sum);
if (!lane) {
  const uint off = (row * (K / GS) + group) * 2;
  xs[off] = peak > 0x7f80 ? NAN : (tiny ? -amax : amax) / 127.0f;
  xs[off + 1] = float(sum);
}
