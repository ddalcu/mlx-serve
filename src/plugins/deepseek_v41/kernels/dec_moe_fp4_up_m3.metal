// dec_moe_fp4_up_m3: M3 Ultra (non-NAX) grouped MXFP4/MXFP8 decode gate+up. Routed experts picked by multiple verify
// rows are read and decoded once per group of up to four rows; the mxfp8 shared expert is read once for all R rows.
// Slots 0 .. TOPK * R - 1 are the (row, pick) pairs, slot TOPK * R the shared expert. Requires TOPK * R <= 64.
const uint lane = thread_index_in_simdgroup;
const uint sg = thread_position_in_grid.x / 32;
const uint P = uint(TOPK * R);
const uint u = sg % (P + 1u);
const uint n_col = sg / (P + 1u);
if (n_col >= uint(N)) return;
if (u == P) {
  float acc[R][2];
  dec_up_shared<R, K, N, T>(sw, sscales, n_col, x, lane, acc);
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < R; ++r) out[(r * (TOPK + 1) + TOPK) * N + n_col] = dec_up_act<T>(acc[r][0], acc[r][1], lim[0], 1.0f);
  }
  return;
}
const uint e = uint(inds[u]);
ulong pairs = 1ul << u;
if (R > 1) {
  const uint ea = lane < P ? uint(inds[lane]) : 0xFFFFFFFFu;
  const uint eb = lane + 32u < P ? uint(inds[lane + 32u]) : 0xFFFFFFFFu;
  const ulong same = ulong(static_cast<simd_vote::vote_t>(simd_ballot(ea == e))) | (ulong(static_cast<simd_vote::vote_t>(simd_ballot(eb == e))) << 32);
  if ((same & ((1ul << u) - 1ul)) != 0ul) return;
  pairs = same;
}
uint idx[4];
float wt[4];
const float limv = lim[0];
while (pairs != 0ul) {
  uint cnt = 0u;
  while (pairs != 0ul && cnt < 4u) {
    idx[cnt] = uint(ctz(pairs));
    wt[cnt] = wts[idx[cnt]];
    pairs &= pairs - 1ul;
    ++cnt;
  }
  if (cnt == 4u) dec_fp4_up_group_store_m3<K, N, TOPK, 4, T>(w, scales, e, n_col, x, idx, wt, limv, lane, out);
  else if (cnt == 3u) dec_fp4_up_group_store_m3<K, N, TOPK, 3, T>(w, scales, e, n_col, x, idx, wt, limv, lane, out);
  else if (cnt == 2u) dec_fp4_up_group_store_m3<K, N, TOPK, 2, T>(w, scales, e, n_col, x, idx, wt, limv, lane, out);
  else dec_fp4_up_group_store_m3<K, N, TOPK, 1, T>(w, scales, e, n_col, x, idx, wt, limv, lane, out);
}
