#pragma clang fp contract(off) reassociate(off)
// A SIMD group owns one output column. Dense rows share weights, routed rows use expert-major launch order.
const uint lane = thread_index_in_simdgroup;
const uint col = thread_position_in_grid.y;
const uint job = thread_position_in_grid.z;
const uint slot = ROUTES ? order[job] : job * TILE;
const uint expert = ROUTES ? ids[slot] : 0;
const uint first = LIMIT ? slot / (ROUTES ? ROUTES : 1) : slot;
const uint n = w_shape[ROUTES ? 1 : 0];
const uint blocks = x_shape[1];
if (ROUTES && expert >= uint(w_shape[0])) {
    if (!lane) y[slot * n + col] = T(as_type<float>(0x7fc00000u));
    return;
}
const size_t row = size_t(expert) * n + col;
float acc[TILE] = {};
float u = 0.0f;
for (uint b = 0; b < blocks; ++b) {
    const size_t wi = (row * blocks + b) * 32 + lane;
    const size_t si = (row / 128) * blocks + b;
    float f[4], g[4];
    fp8r_dq4(((const device uint*)w)[wi], 256.0f, f);
    if constexpr (LIMIT != 0) fp8r_dq4(((const device uint*)up)[wi], 256.0f, g);
    for (uint j = 0; j < TILE; ++j) {
        if (first + j >= uint(x_shape[0])) break;
        const uint base = ((first + j) * blocks + b) * 33;
        float a[4];
        fp8r_dq4(x[base + lane], 256.0f, a);
        const float sx = as_type<float>(x[base + 32]);
        float dot_w = 0.0f, dot_u = 0.0f;
        for (uint i = 0; i < 4; ++i) {
            dot_w += a[i] * f[i];
            if constexpr (LIMIT != 0) dot_u += a[i] * g[i];
        }
        for (ushort d = 16; d; d >>= 1) {
            dot_w += simd_shuffle_xor(dot_w, d);
            if constexpr (LIMIT != 0) dot_u += simd_shuffle_xor(dot_u, d);
        }
        acc[j] += (dot_w * sx) * sc[si];
        if constexpr (LIMIT != 0) u += (dot_u * sx) * us[si];
    }
}
if (!lane) {
    if constexpr (LIMIT != 0) {
        // Preserve the projection, SiLU and product BF16 boundaries. Invalid blocks propagate through the clamp.
        const float gate = min(float(bfloat16_t(acc[0])), float(LIMIT));
        const float val = clamp(float(bfloat16_t(u)), -float(LIMIT), float(LIMIT));
        const float silu = float(bfloat16_t(gate / (1.0f + metal::precise::exp(-gate))));
        const bool bad = ((as_type<uint>(acc[0]) & 0x7fffffffu) > 0x7f800000u) ||
                         ((as_type<uint>(u) & 0x7fffffffu) > 0x7f800000u);
        y[slot * n + col] = T(bad ? as_type<float>(0x7fc00000u) : silu * val);
    } else {
        for (uint j = 0; j < TILE && first + j < uint(x_shape[0]); ++j)
            y[(slot + j) * n + col] = T(acc[j]);
    }
}
#undef kernel
