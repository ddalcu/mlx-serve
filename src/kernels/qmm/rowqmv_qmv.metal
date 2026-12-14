const uint lane = thread_index_in_simdgroup;
const int r = int(thread_position_in_threadgroup.x) / 32;
const int row0 = int(thread_position_in_grid.y) * RPS;
if constexpr (TILE != 1) {
  constexpr int VPL = BITS == 4 ? 16 : 8;
  constexpr int KB = K * BITS / 8;
  constexpr int KG = K / GS;
  // All columns of a vocabulary tile share the same input sums.
  constexpr bool shared_sums = BLOCKS >= 16;
  threadgroup float sums[shared_sums ? TILE * 8 * 32 : 1];
  if constexpr (shared_sums) {
    for (uint v = thread_position_in_threadgroup.y; v < TILE * 8; v += BLOCKS) {
      float unused[8];
      sums[v * 32 + lane] = rq_load<BITS>(x + (v % TILE) * K + (v / TILE) * 256 + lane * 8, unused);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  float tmp[TILE][RPS] = {};
  for (int i = 0; i < K; i += 32 * VPL) {
    const int col = i + lane * VPL;
    const device uint8_t* wp = (const device uint8_t*)w + size_t(row0)*KB + (col * BITS / 8);
    const int group = row0 * KG + col / GS;
    #pragma unroll
    for (int t=0; t<TILE; ++t) {
      float xt[VPL];
      const float local_sum = rq_load<BITS>(x + (r*TILE+t)*K + col, xt);
      const float sum = shared_sums ? sums[((i / 256) * TILE + t) * 32 + lane] : local_sum;
      #pragma unroll
      for (int j=0; j<RPS; ++j)
        tmp[t][j] += rq_qdot<BITS>(wp+j*KB,xt,float(scales[group+j*KG]),float(biases[group+j*KG]),sum);
    }
  }
  for (int t=0; t<TILE; ++t)
    for (int j=0; j<RPS; ++j) {
      const bfloat val = bfloat(simd_sum(tmp[t][j]));
      if (lane == 0) {
        float rel = max(float(val),0.0f);
        y[size_t(r*TILE+t)*N+row0+j] = RELU2 ? bfloat(rel*rel) : val;
      }
    }
  return;
}
float acc[RPS];
rq_rowdot<K, GS, RPS, BITS>((const device uint8_t*)w + size_t(row0) * (K * BITS / 8), scales + size_t(row0) * (K / GS),
                      biases + size_t(row0) * (K / GS), x + size_t(r) * K, lane, acc);
if (lane == 0)
  for (int j = 0; j < RPS; j++) {
    if (RELU2) {
      const float h = metal::max(float(bfloat(acc[j])), 0.0f);
      y[size_t(r) * N + row0 + j] = bfloat(h * h);
    } else {
      y[size_t(r) * N + row0 + j] = bfloat(acc[j]);
    }
  }
