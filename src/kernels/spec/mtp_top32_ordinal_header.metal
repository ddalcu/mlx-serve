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
#define TOP32_EMIT(row, r, mo, mi) token_ids[size_t(row) * TOPK + TOPK - 1u - r] = mi
#endif
