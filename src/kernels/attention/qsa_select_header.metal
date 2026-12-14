// Monotone f32 -> uint32: ascending order preserved, NaN above every
// number, -0.0 and +0.0 the SAME key (torch compares them equal, and a
// relu sum can produce either).
inline uint msv_qsa_ord(float v) {
  if (metal::isnan(v)) { return 0xFFFFFFFFu; }
  if (v == 0.0f) { return 0x80000000u; }
  uint u = as_type<uint>(v);
  return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}

inline float4 msv_qsa_load4(const device float* p) { return *(const device float4*)p; }
inline float4 msv_qsa_load4(const constant float* p) { return *(const constant float4*)p; }

// One element's run-length histogram push (shared by scalar, float4, and indirect walks).
inline void msv_qsa_hist_push(
    uint u, uint fixed, uint hi_b, uint pref, uint shift, uint nbins,
    thread uint& last_d, thread uint& run, threadgroup metal::atomic_uint* hist) {
  if (fixed != 0u && (u >> hi_b) != pref) return;
  const uint d = (u >> shift) & (nbins - 1u);
  if (d == last_d) {
    run += 1u;
  } else {
    if (run != 0u) metal::atomic_fetch_add_explicit(&hist[last_d], run, metal::memory_order_relaxed);
    last_d = d;
    run = 1u;
  }
}

// A scan spans at most 1024 threads x 4 entries. Count greater and equal keys
// together, then unpack before adding to the running totals across scans.
inline uint2 msv_qsa_scan(uint gt, uint eq, uint lane, uint sg, uint nsg, threadgroup uint* sums) {
  const uint counts = gt | (eq << 16);
  const uint pre = metal::simd_prefix_exclusive_sum(counts);
  const uint total = metal::simd_sum(counts);
  if (lane == 0u) sums[sg] = total;
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  const uint group = lane < nsg ? sums[lane] : 0u;
  const uint off = metal::simd_shuffle(metal::simd_prefix_exclusive_sum(group), sg);
  return uint2(pre + off, metal::simd_sum(group));
}
