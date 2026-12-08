threadgroup atomic_uint hist[E_MAX];
threadgroup uint offsets[E_MAX];
threadgroup uint tile_off[E_MAX];
threadgroup uint cursor[E_MAX];
threadgroup uint vals[512];
threadgroup uint total_tiles;

const uint tid = thread_index_in_threadgroup;
const uint M = uint(inds_shape[0]);

for (uint e = tid; e < uint(E); e += 256u) {
  atomic_store_explicit(&hist[e], 0u, memory_order_relaxed);
}
for (uint i = tid; i < M; i += 256u) {
  vals[i] = inds[i];
  sorted_rows[i] = 0u;
}
threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

for (uint i = tid; i < M; i += 256u) {
  const uint e = vals[i];
  if (e < uint(E)) {
    atomic_fetch_add_explicit(&hist[e], 1u, memory_order_relaxed);
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (tid == 0u) {
  uint off = 0u;
  uint tb = 0u;
  for (uint e = 0u; e < uint(E); ++e) {
    const uint c = atomic_load_explicit(&hist[e], memory_order_relaxed);
    offsets[e] = off;
    cursor[e] = off;
    tile_off[e] = tb;
    off += c;
    tb += (c + uint(MAX_TILE) - 1u) / uint(MAX_TILE);
  }
  total_tiles = tb;
  tile_count[0] = tb;
  for (uint i = 0u; i < M; ++i) {
    const uint e = vals[i];
    if (e < uint(E)) {
      const uint pos = cursor[e]++;
      inverse[i] = pos;
      sorted_rows[pos] = i / uint(TOPK);
    } else {
      inverse[i] = off;
    }
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint e = tid; e < uint(E); e += 256u) {
  const uint c = atomic_load_explicit(&hist[e], memory_order_relaxed);
  const uint base = offsets[e];
  const uint tb = tile_off[e];
  for (uint t = 0u; t * uint(MAX_TILE) < c; ++t) {
    const uint rem = c - t * uint(MAX_TILE);
    const uint cnt = rem < uint(MAX_TILE) ? rem : uint(MAX_TILE);
    const uint ti = (tb + t) * 3u;
    tiles[ti] = e;
    tiles[ti + 1u] = base + t * uint(MAX_TILE);
    tiles[ti + 2u] = cnt;
  }
}
for (uint k = total_tiles * 3u + tid; k < M * 3u; k += 256u) {
  tiles[k] = 0u;
}
