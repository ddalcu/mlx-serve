// A bit per assignment preserves the input order of ties, even across simdgroups.
threadgroup atomic_uint masks[16][256];
threadgroup uint offsets[256], totals[8], active;
const uint t = thread_index_in_threadgroup;
const uint sg = t / 32;
const uint n = uint(ids_shape[0]);
const uint groups = (n + 31) / 32;
for (uint j = 0; j < groups; ++j) atomic_store_explicit(&masks[j][t], 0u, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint i = t; i < n; i += 256) {
    atomic_fetch_or_explicit(&masks[i / 32][(ids[i] & 255u)], 1u << (i % 32), memory_order_relaxed);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// Scan row and tile counts together. Neither half can reach 65536.
uint count = 0;
for (uint j = 0; j < groups; ++j) count += popcount(atomic_load_explicit(&masks[j][t], memory_order_relaxed));
const uint nt = (count + 31) / 32;
const uint pair = count | (nt << 16);
uint start = simd_prefix_exclusive_sum(pair);
if (t % 32 == 31) totals[sg] = start + pair;
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint j = 0; j < sg; ++j) start += totals[j];
const uint row = start & 65535u;
offsets[t] = row;
for (uint j = 0; j < nt; ++j) {
    ((device uint4*)tiles)[(start >> 16) + j] = uint4(row + 32*j, t, min(32u, count - 32*j), 0u);
}
if (t == 255) { active = (start >> 16) + nt; tile_count[0] = active; }
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint j = active + t; j < min(n, 256u) + groups; j += 256) ((device uint4*)tiles)[j] = uint4(0u);
for (uint i = t; i < n; i += 256) {
    const uint key = (ids[i] & 255u);
    uint pos = offsets[key];
    for (uint j = 0; j <= i / 32; ++j) {
        const uint mask = atomic_load_explicit(&masks[j][key], memory_order_relaxed);
        pos += popcount(j < i / 32 ? mask : mask & ((1u << (i % 32)) - 1u));
    }
    inverse[i] = pos;
    sorted[pos] = key;
    lhs[pos] = i / 8;
}
