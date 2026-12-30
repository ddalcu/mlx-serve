// dec_moe_fp4_down: routed (mxfp4) and shared (mxfp8) down projections, combine, and optional hc expand (`!NO_EXPAND`).
// A threadgroup takes NC adjacent output columns of row r (simdgroup j < TOPK: j-th pick, TOPK: shared expert), cycling
// rows across 64-group column tiles when R > 1 so shared and repeated routed weights stay cache-resident.
constexpr uint GCOLS = uint(N / NC);
constexpr uint TILE = (R > 1 && GCOLS >= 128u && GCOLS % 64u == 0u) ? 64u : GCOLS;
const uint lin = R > 1 ? (threadgroup_position_in_grid.y * GCOLS + threadgroup_position_in_grid.x) : 0u;
const uint r = R > 1 ? ((lin / TILE) % uint(R)) : threadgroup_position_in_grid.y;
const uint d0 = (R > 1 ? ((lin / (TILE * uint(R))) * TILE + (lin % TILE)) : threadgroup_position_in_grid.x) * uint(NC);
const uint sgi = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint c = lane % NC;
threadgroup float part[NC * (TOPK + 1)];
float acc;
if (sgi == uint(TOPK)) {
  acc = dec_fp4_down_shared<K, T>(sw, sscales, d0 + c, x + size_t(r * (TOPK + 1) + TOPK) * K, lane / NC, 32 / NC);
} else {
  acc = dec_fp4_down_routed<K, T>(w, scales, size_t(inds[r * TOPK + sgi]) * N + d0 + c, x + size_t(r * (TOPK + 1) + sgi) * K, lane / NC, 32 / NC);
}
#pragma unroll
for (uint o = 16; o >= uint(NC); o >>= 1) acc += simd_shuffle_xor(acc, o);
if (lane < uint(NC)) part[lane * (TOPK + 1) + sgi] = acc;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sgi == 0 && lane < uint(NC * HC)) {
  const uint cc = lane / HC;
  const uint h = lane % HC;
  const uint d = d0 + cc;
  float s = 0.0f;
  for (int j = 0; j <= TOPK; ++j) s += part[cc * (TOPK + 1) + j];
  if constexpr (NO_EXPAND) {
    out[r * N + d] = T(s);
  } else {
    const float y = float(T(s));
    float a = 0.0f;
    for (int j = 0; j < HC; ++j) a = metal::fma(comb[(r * HC + j) * HC + h], float(res[(r * HC + j) * N + d]), a);
    out[(r * HC + h) * N + d] = T(metal::fma(post[r * HC + h], y, a));
  }
}
