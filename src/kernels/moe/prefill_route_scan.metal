#ifdef ROUTE_TILES
// One thread per expert. Both prefixes fit in 16 bits for <= 2048 assignments.
threadgroup uint sums[8];
const uint e = thread_index_in_threadgroup;
const uint nb = uint(counts_shape[0]) / E;
uint count = 0;
for (uint b = 0; b < nb; ++b) count += counts[b * E + e];
const uint nt = (count + BM - 1) / BM;
const uint pair = count | (nt << 16);
uint prefix = simd_prefix_exclusive_sum(pair);
if (e % 32 == 31) sums[e / 32] = prefix + pair;
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint j = 0; j < e / 32; ++j) prefix += sums[j];
uint row = prefix & 65535u;
for (uint j = 0; j < nt; ++j)
  ((device uint4*)tiles)[(prefix >> 16) + j] = uint4(row + j * BM, e, min(uint(BM), count - j * BM), 0u);
if (e == 255) tile_count[0] = (prefix >> 16) + nt;
for (uint b = 0; b < nb; ++b) {
  offsets[b * E + e] = row;
  row += counts[b * E + e];
}
#undef ROUTE_TILES
#else
threadgroup uint totals[E];
const uint lane = thread_index_in_threadgroup;
const uint nb = uint(counts_shape[0]) / E;
for (uint e = lane; e < E; e += 256) {
  uint total = 0;
  for (uint b = 0; b < nb; ++b) total += counts[b * E + e];
  totals[e] = total;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint e = lane; e < E; e += 256) {
  uint run = 0;
  for (uint j = 0; j < e; ++j) run += totals[j];
  for (uint b = 0; b < nb; ++b) {
    offsets[b * E + e] = run;
    run += counts[b * E + e];
  }
}
#endif
