// PF_INT8 >= 1, after a producer's head (`pre_rq.metal`, `norm_rq.metal`) that staged its J streams' row in `rq_x`
// [J * D], as X holds it: each stream's row rotated and quantized as w8a8's GEMM reads it (`rq_header.metal`), XQ
// [J, S, D] int8 and XS [J, S] f32; SIGNS [D] is w8a8's +-1 vector. A SIMD group a block of 256 (a lane 8 contiguous
// values), the J * D / 256 blocks dealt over the threadgroup's groups. One threadgroup a row, every thread live (the
// barriers).
static_assert(D % 256 == 0 && TG % 32 == 0, "blocks of 256 over whole SIMD groups");
threadgroup_barrier(mem_flags::mem_threadgroup);
constexpr uint RQ_NB = D / 256;
constexpr uint RQ_ALL = J * RQ_NB;
constexpr uint RQ_CH = (RQ_ALL + NSG - 1) / NSG;
threadgroup float rq_max[RQ_ALL];
float rq_v[RQ_CH][8];
for (uint c = 0; c < RQ_CH; c++) {
  const uint b = sg + NSG * c;
  if (b >= RQ_ALL) break;
  const uint col = (b % RQ_NB) * 256 + lane * 8;
  const threadgroup T* src = rq_x + (b / RQ_NB) * D + col;
  const vec<T, 4> s0 = *(const device vec<T, 4>*)(SIGNS + col);
  const vec<T, 4> s1 = *(const device vec<T, 4>*)(SIGNS + col + 4);
  for (int p = 0; p < 4; p++) {
    rq_v[c][p] = float(src[p]) * float(s0[p]);
    rq_v[c][p + 4] = float(src[p + 4]) * float(s1[p]);
  }
  const float am = msv_rq_rotate(rq_v[c], lane);
  if (lane == 0) rq_max[b] = am;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint c = 0; c < RQ_CH; c++) {
  const uint b = sg + NSG * c;
  if (b >= RQ_ALL) break;
  const uint j = b / RQ_NB;
  float amax = rq_max[j * RQ_NB];
  for (uint i = 1; i < RQ_NB; i++) amax = max(amax, rq_max[j * RQ_NB + i]);
  const float sc = msv_rq_scale(amax);
  msv_rq_store(rq_v[c], sc, XQ + (size_t(j) * S + row) * D + (b % RQ_NB) * 256 + lane * 8);
  if (b % RQ_NB == 0 && lane == 0) XS[j * S + row] = sc;
}
