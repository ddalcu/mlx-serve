// dec_moe_fp4_up: routed (mxfp4) and shared (mxfp8) gate and up with clamped SwiGLU. Within each TILE-column block,
// the shared expert runs first in <= 4-row chunks and routed simdgroups coalesce duplicate-expert pairs across rows
// (`R > 1, TOPK * R <= 64`) via simd_ballot.
constexpr uint PICKS = uint(TOPK * R);
constexpr uint SLOTS = PICKS + 1u;
constexpr uint TILE = (N % 8 == 0) ? 8u : uint(N);
const uint lane = thread_index_in_simdgroup;
const uint sg = thread_position_in_grid.x / 32;
if (sg >= uint(N) * SLOTS) return;
const uint block = sg / (TILE * SLOTS);
const uint off = sg % (TILE * SLOTS);
if (off < TILE) {
  const uint n_col = block * TILE + off;
  const float limit = lim[0];
  if constexpr (R <= 4) {
    dec_fp4_up_shared_chunk<R, K, N, TOPK, T>(sw, sscales, n_col, x, lane, limit, out);
  } else if constexpr (R <= 8) {
    dec_fp4_up_shared_chunk<4, K, N, TOPK, T>(sw, sscales, n_col, x, lane, limit, out);
    dec_fp4_up_shared_chunk<R - 4, K, N, TOPK, T>(sw, sscales, n_col, x + 4 * K, lane, limit, out + 4 * (TOPK + 1) * N);
  } else if constexpr (R <= 12) {
    dec_fp4_up_shared_chunk<4, K, N, TOPK, T>(sw, sscales, n_col, x, lane, limit, out);
    dec_fp4_up_shared_chunk<4, K, N, TOPK, T>(sw, sscales, n_col, x + 4 * K, lane, limit, out + 4 * (TOPK + 1) * N);
    dec_fp4_up_shared_chunk<R - 8, K, N, TOPK, T>(sw, sscales, n_col, x + 8 * K, lane, limit, out + 8 * (TOPK + 1) * N);
  } else {
    dec_fp4_up_shared_chunk<4, K, N, TOPK, T>(sw, sscales, n_col, x, lane, limit, out);
    dec_fp4_up_shared_chunk<4, K, N, TOPK, T>(sw, sscales, n_col, x + 4 * K, lane, limit, out + 4 * (TOPK + 1) * N);
    dec_fp4_up_shared_chunk<4, K, N, TOPK, T>(sw, sscales, n_col, x + 8 * K, lane, limit, out + 8 * (TOPK + 1) * N);
    dec_fp4_up_shared_chunk<R - 12, K, N, TOPK, T>(sw, sscales, n_col, x + 12 * K, lane, limit, out + 12 * (TOPK + 1) * N);
  }
  return;
}
const uint ro = off - TILE;
const uint u = ro / TILE;
const uint p = R >= 4 ? (PICKS - 1u - u) : u;
const uint n_col = block * TILE + (ro % TILE);
const uint e = inds[p];
if constexpr (R > 1 && PICKS <= 64) {
  const uint ea = lane < PICKS ? uint(inds[lane]) : 0xFFFFFFFFu;
  const uint eb = lane + 32u < PICKS ? uint(inds[lane + 32u]) : 0xFFFFFFFFu;
  const ulong same = ulong(static_cast<simd_vote::vote_t>(simd_ballot(ea == e))) |
                     (ulong(static_cast<simd_vote::vote_t>(simd_ballot(eb == e))) << 32);
  const ulong earlier = p == 0u ? 0ul : ((1ul << p) - 1ul);
  if (uint(popcount(same & earlier)) & 1u) return;
  const ulong others = same & ~(earlier | (1ul << p));
  if (others != 0ul) {
    const uint q = uint(ctz(others));
    const uint r0 = p / uint(TOPK), r1 = q / uint(TOPK);
    float acc2[2][2];
    dec_fp4_up_routed_pair<K, N, T>(w, scales, size_t(e) * (2 * N) + n_col, x + size_t(r0) * K, x + size_t(r1) * K, lane, acc2);
    if (lane == 0) {
      const float limit = lim[0];
      out[(r0 * uint(TOPK + 1) + p % uint(TOPK)) * N + n_col] = dec_up_act<T>(acc2[0][0], acc2[0][1], limit, wts[p]);
      out[(r1 * uint(TOPK + 1) + q % uint(TOPK)) * N + n_col] = dec_up_act<T>(acc2[1][0], acc2[1][1], limit, wts[q]);
    }
    return;
  }
}
const uint r = p / uint(TOPK);
float acc[2];
dec_fp4_up_routed<K, N, T>(w, scales, size_t(e) * (2 * N) + n_col, x + size_t(r) * K, lane, acc);
if (lane == 0) out[(r * uint(TOPK + 1) + p % uint(TOPK)) * N + n_col] = dec_up_act<T>(acc[0], acc[1], lim[0], wts[p]);
