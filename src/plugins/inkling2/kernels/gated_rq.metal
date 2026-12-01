// Inkling 2, PF_INT8 >= 1: a prompt chunk's attention rows ATT [S * D] (T) times their output gate GATE [S * D] f32,
// rounded to T as gated.metal leaves them, then rotated and quantized as w8a8's GEMM reads them (`rq_header.metal`):
// XQ [S, D] int8, XS [S] f32; SIGNS [D] T is w8a8's +-1 vector. grid (256, S), threadgroup (256, 1): one threadgroup
// a row, a SIMD group a block of 256 at a time (a lane 8 contiguous values), the D / 256 blocks dealt over the 8 groups.
static_assert(D % 256 == 0, "blocks of 256");
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint row = threadgroup_position_in_grid.y;
constexpr uint NB = D / 256;
constexpr uint NSG = 8;
constexpr uint CH = (NB + NSG - 1) / NSG;
threadgroup float rq_max[NB];
float v[CH][8];
for (uint c = 0; c < CH; c++) {
  const uint b = sg + NSG * c;
  if (b >= NB) break;
  const uint col = b * 256 + lane * 8;
  const size_t at = size_t(row) * D + col;
  const vec<T, 4> a0 = *(const device vec<T, 4>*)(ATT + at);
  const vec<T, 4> a1 = *(const device vec<T, 4>*)(ATT + at + 4);
  const float4 g0 = *(const device float4*)(GATE + at);
  const float4 g1 = *(const device float4*)(GATE + at + 4);
  const vec<T, 4> s0 = *(const device vec<T, 4>*)(SIGNS + col);
  const vec<T, 4> s1 = *(const device vec<T, 4>*)(SIGNS + col + 4);
  for (int p = 0; p < 4; p++) {
    v[c][p] = float(T(float(a0[p]) * g0[p])) * float(s0[p]);
    v[c][p + 4] = float(T(float(a1[p]) * g1[p])) * float(s1[p]);
  }
  const float am = msv_rq_rotate(v[c], lane);
  if (lane == 0) rq_max[b] = am;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
float amax = rq_max[0];
for (uint i = 1; i < NB; i++) amax = max(amax, rq_max[i]);
const float sc = msv_rq_scale(amax);
for (uint c = 0; c < CH; c++) {
  const uint b = sg + NSG * c;
  if (b >= NB) break;
  msv_rq_store(v[c], sc, XQ + size_t(row) * D + b * 256 + lane * 8);
}
if (sg == 0 && lane == 0) XS[row] = sc;
