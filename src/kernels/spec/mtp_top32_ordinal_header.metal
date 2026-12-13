inline uint msv_top32_ordinal(float v) {
    if (isnan(v))  { return 0xFFFFFFFFu; }
    if (v == 0.0f) { return 0x80000000u; }
    uint u = as_type<uint>(v);
    return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}

// Monotone map for DFlash top-K: NaN and -Inf map to 0 (strictly below every
// finite float, since -FLT_MAX maps to 0x00800000) so they are never selected.
inline uint msv_top32_ordinal_nonan(float v) {
    if (isnan(v) || v == -INFINITY) { return 0u; }
    if (v == 0.0f) { return 0x80000000u; }
    uint u = as_type<uint>(v);
    return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}

inline float msv_top32_from_ordinal(uint ord) {
    if (ord == 0xFFFFFFFFu) { return NAN; }
    if (ord == 0x80000000u) { return 0.0f; }
    uint u = (ord & 0x80000000u) ? (ord & 0x7FFFFFFFu) : (~ord);
    return as_type<float>(u);
}

#ifndef TOP32_EMIT
#define TOP32_EMIT(row, r, mo, mi) token_ids[size_t(row) * TOPK + TOPK - 1u - r] = (TOPK == 1 ? ~mi : mi)
#endif

inline bool msv_top_greater(uint2 a, uint2 b) {
    return a.x > b.x || (a.x == b.x && a.y > b.y);
}

// Keep the larger half of two descending lists. Reversing the second makes the pair bitonic.
template <uint K>
inline uint2 msv_top_merge(uint2 a, uint2 b, uint lane) {
    constexpr uint width = K <= 1 ? 1 : K <= 2 ? 2 : K <= 4 ? 4 : K <= 8 ? 8 : K <= 16 ? 16 : 32;
    b = simd_shuffle_xor(b, ushort(width - 1));
    if (msv_top_greater(b, a)) a = b;
    #pragma unroll
    for (uint d = width / 2; d > 0; d >>= 1) {
        b = simd_shuffle_xor(a, ushort(d));
        if (msv_top_greater(b, a) != bool(lane & d)) a = b;
    }
    return a;
}

template <uint K>
inline uint2 msv_top_finish(uint2 a, threadgroup uint2* lists, uint sg, uint lane) {
    lists[sg * 32 + lane] = a;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        for (uint i = 1; i < 8; ++i) a = msv_top_merge<K>(a, lists[i * 32 + lane], lane);
    }
    return a;
}
