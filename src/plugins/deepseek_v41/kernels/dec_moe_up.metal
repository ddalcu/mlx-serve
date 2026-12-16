// Give the shared expert the first tile of each block. Smaller batches interleave
// shared work with routed columns to avoid a long tail of repeated picks.
const uint lane = thread_index_in_simdgroup;
const uint sg = thread_position_in_grid.x / 32;
constexpr bool WIDE = R == 1 && (SBITS == 0 || SBITS == 8);
constexpr uint WIDTH = WIDE ? 8 : 32;
constexpr uint TILE = R >= 5 || N % WIDTH != 0 ? N : WIDTH;
constexpr uint PICKS = TOPK * R;
constexpr uint SLOTS = PICKS + 1;
const uint block = sg / (TILE * SLOTS);
const uint offset = sg % (TILE * SLOTS);
threadgroup half2 lut[1u << (2 * BITS)];
// Odd widths can put different slots in the same threadgroup.
if constexpr (N % 2 != 0) {
  dec_up_table<BITS>(lut, thread_index_in_threadgroup, threads_per_threadgroup.x);
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
if (offset < TILE) {
  const uint n_col = block * TILE + offset;
  constexpr int FIRST = R <= 4 ? R : (R + 1) / 2;
  dec_up_tile<SBITS, SGS, K, N, TOPK, FIRST>(sw, sscales, sbiases, n_col, x, lane, lim[0], out);
  if constexpr (R > FIRST)
    dec_up_tile<SBITS, SGS, K, N, TOPK, R - FIRST>(
        sw, sscales, sbiases, n_col, x + FIRST * K, lane, lim[0], out + FIRST * (TOPK + 1) * N);
  return;
}
// Remove the shared tiles from the linear index. For large batches, start
// at the last pick so repeated picks retire before their leader finishes.
const uint routed = sg - (block + 1) * TILE;
constexpr uint STRIPE = R > 2 && R < 5 && N % 6 == 0 ? N / 3 : N;
const uint tile = routed / STRIPE;
const uint p = R >= 5 ? PICKS - 1 - tile : tile % PICKS;
const uint n_col = tile / PICKS * STRIPE + routed % STRIPE;
const uint e = inds[p];
ulong others = 0;
if (R > 1) {
  // Only the first pick of each triple runs the dot products.
  const uint ea = lane < PICKS ? uint(inds[lane]) : 0xFFFFFFFFu;
  const uint eb = lane + 32 < PICKS ? uint(inds[lane + 32]) : 0xFFFFFFFFu;
  const ulong same = ulong(static_cast<simd_vote::vote_t>(simd_ballot(ea == e))) | (ulong(static_cast<simd_vote::vote_t>(simd_ballot(eb == e))) << 32);
  const ulong earlier = (1ul << p) - 1ul;
  if (uint(popcount(same & earlier)) % 3) return;
  others = same & ~(earlier | (1ul << p));
}
if constexpr (N % 2 == 0) {
  dec_up_table<BITS>(lut, thread_index_in_threadgroup, threads_per_threadgroup.x);
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
const uint q = others ? uint(ctz(others)) : p;
others &= others - 1;
const uint t = others ? uint(ctz(others)) : p;
const uint xrow[3] = {p / TOPK, q / TOPK, t / TOPK};
const uint row = e * (2 * N) + n_col;
float acc[3][2];
if (t != p) {
  dec_up_routed<BITS, GS, K, N, 3, T>(w, scales, biases, row, x, xrow, lane, acc, lut);
} else if (q != p) {
  dec_up_routed<BITS, GS, K, N, 2, T>(w, scales, biases, row, x, xrow, lane, acc, lut);
} else {
  dec_up_routed<BITS, GS, K, N, 1, T, WIDE>(w, scales, biases, row, x, xrow, lane, acc, lut);
}
if (lane == 0) {
  const uint picks[3] = {p, q, t};
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    if (i && picks[i] == p) break;
    out[(xrow[i] * (TOPK + 1) + picks[i] % TOPK) * N + n_col] = dec_up_act<T>(acc[i][0], acc[i][1], lim[0], wts[picks[i]]);
  }
}
