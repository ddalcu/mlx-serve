// dec_moe_fp4_down_m3: M3 Ultra (non-NAX) grouped MXFP4/MXFP8 decode down. One threadgroup owns NC output columns of
// all ROWS rows: each distinct routed expert is read and decoded once per group of up to four rows; the mxfp8 shared
// expert is read and decoded once for all ROWS rows. Slot sums follow the original order, rounded to T before hcExpand.
const uint d0 = threadgroup_position_in_grid.x * NC;
const uint sgi = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint c = lane % NC;
threadgroup float part[NC * ROWS * (TOPK + 1)];

if (sgi == uint(TOPK)) {
  float acc[ROWS];
  dec_fp4_down_shared_rows_m3<ROWS, K, TOPK, T>(sw, sscales, d0 + c, x, lane / NC, 32 / NC, acc);
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    float a = acc[r];
#pragma unroll
    for (uint o = 16; o >= uint(NC); o >>= 1) a += simd_shuffle_xor(a, o);
    if (lane < uint(NC)) part[(r * (TOPK + 1) + TOPK) * NC + lane] = a;
  }
} else {
  constexpr int PAIRS = ROWS * TOPK;
  // Each lane holds two picks. The first matching slot owns all outputs for its expert.
  const uint ea = lane < PAIRS ? uint(inds[lane]) : 0xFFFFFFFFu;
  const uint eb = lane + 32u < PAIRS ? uint(inds[lane + 32u]) : 0xFFFFFFFFu;
  for (uint p = sgi; p < uint(PAIRS); p += uint(TOPK)) {
    const uint e = uint(inds[p]);
    ulong pairs = ulong(static_cast<simd_vote::vote_t>(simd_ballot(ea == e))) | (ulong(static_cast<simd_vote::vote_t>(simd_ballot(eb == e))) << 32);
    if ((pairs & ((1ul << p) - 1ul)) != 0ul) continue;
    uint idx[4];
    while (pairs != 0ul) {
      uint cnt = 0u;
      while (pairs != 0ul && cnt < 4u) {
        idx[cnt++] = uint(ctz(pairs));
        pairs &= pairs - 1ul;
      }
      if (cnt == 4u) dec_fp4_down_group_store_m3<K, N, TOPK, NC, 4, T>(w, scales, e, d0, c, x, idx, lane / NC, 32 / NC, part, lane);
      else if (cnt == 3u) dec_fp4_down_group_store_m3<K, N, TOPK, NC, 3, T>(w, scales, e, d0, c, x, idx, lane / NC, 32 / NC, part, lane);
      else if (cnt == 2u) dec_fp4_down_group_store_m3<K, N, TOPK, NC, 2, T>(w, scales, e, d0, c, x, idx, lane / NC, 32 / NC, part, lane);
      else if (cnt == 1u) dec_fp4_down_group_store_m3<K, N, TOPK, NC, 1, T>(w, scales, e, d0, c, x, idx, lane / NC, 32 / NC, part, lane);
    }
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sgi == 0 && lane < uint(NC * HC)) {
  const uint cc = lane / HC;
  const uint h = lane % HC;
  const uint d = d0 + cc;
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    float s = 0.0f;
    for (int j = 0; j <= TOPK; ++j) s += part[(r * (TOPK + 1) + j) * NC + cc];
    const float y = float(T(s));
    float a = 0.0f;
    for (int j = 0; j < HC; ++j) a = metal::fma(comb[(r * HC + j) * HC + h], float(res[(r * HC + j) * N + d]), a);
    out[(r * HC + h) * N + d] = T(metal::fma(post[r * HC + h], y, a));
  }
}
