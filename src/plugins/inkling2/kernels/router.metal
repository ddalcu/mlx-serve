// Inkling 2, a few rows: the router's logits SC [S, E] f32, the MLP's normed input X [1, S, D] (T) over the
// router's rows RT [E, D] f32. MLX's f32 matmul at two rows and more is several times a one-row launch's latency.
// TILED == 0: grid (32 * E, S), one SIMD group per (expert, row).
// TILED == 1 (NAX): grid (32 * E, ceil(S / 8)), one SIMD group owns one expert over up to 8 rows, reading RT once.
const uint lane = thread_index_in_simdgroup;
if constexpr (!TILED) {
    const uint ex = thread_position_in_grid.x / 32;
    const uint row = thread_position_in_grid.y;
    float dot = 0.0f;
    for (uint i = lane; i < D; i += 32) dot += float(X[row * D + i]) * RT[ex * D + i];
    dot = simd_sum(dot);
    if (lane == 0) SC[row * E + ex] = dot;
} else {
    constexpr uint RB = 8;
    const uint ex = threadgroup_position_in_grid.x;
    const uint r0 = threadgroup_position_in_grid.y * RB;
    const uint S = X_shape[1];
    const uint cnt = (r0 < S) ? min(RB, S - r0) : 0u;
    if (cnt == 0u) return;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    const size_t woff = size_t(ex) * D;
    const size_t xoff = size_t(r0) * D;
    if constexpr (D % 4 == 0) {
        for (uint i = lane * 4u; i < D; i += 128u) {
            const float4 w = float4(RT[woff + i], RT[woff + i + 1u], RT[woff + i + 2u], RT[woff + i + 3u]);
            a0 += dot(float4(float(X[xoff + i]), float(X[xoff + i + 1u]), float(X[xoff + i + 2u]), float(X[xoff + i + 3u])), w);
            if (cnt > 1u) { const size_t o = xoff + size_t(1) * D + i; a1 += dot(float4(float(X[o]), float(X[o + 1u]), float(X[o + 2u]), float(X[o + 3u])), w); }
            if (cnt > 2u) { const size_t o = xoff + size_t(2) * D + i; a2 += dot(float4(float(X[o]), float(X[o + 1u]), float(X[o + 2u]), float(X[o + 3u])), w); }
            if (cnt > 3u) { const size_t o = xoff + size_t(3) * D + i; a3 += dot(float4(float(X[o]), float(X[o + 1u]), float(X[o + 2u]), float(X[o + 3u])), w); }
            if (cnt > 4u) { const size_t o = xoff + size_t(4) * D + i; a4 += dot(float4(float(X[o]), float(X[o + 1u]), float(X[o + 2u]), float(X[o + 3u])), w); }
            if (cnt > 5u) { const size_t o = xoff + size_t(5) * D + i; a5 += dot(float4(float(X[o]), float(X[o + 1u]), float(X[o + 2u]), float(X[o + 3u])), w); }
            if (cnt > 6u) { const size_t o = xoff + size_t(6) * D + i; a6 += dot(float4(float(X[o]), float(X[o + 1u]), float(X[o + 2u]), float(X[o + 3u])), w); }
            if (cnt > 7u) { const size_t o = xoff + size_t(7) * D + i; a7 += dot(float4(float(X[o]), float(X[o + 1u]), float(X[o + 2u]), float(X[o + 3u])), w); }
        }
    } else {
        for (uint i = lane; i < D; i += 32u) {
            const float w = RT[woff + i];
            a0 += float(X[xoff + i]) * w;
            if (cnt > 1u) a1 += float(X[xoff + size_t(1) * D + i]) * w;
            if (cnt > 2u) a2 += float(X[xoff + size_t(2) * D + i]) * w;
            if (cnt > 3u) a3 += float(X[xoff + size_t(3) * D + i]) * w;
            if (cnt > 4u) a4 += float(X[xoff + size_t(4) * D + i]) * w;
            if (cnt > 5u) a5 += float(X[xoff + size_t(5) * D + i]) * w;
            if (cnt > 6u) a6 += float(X[xoff + size_t(6) * D + i]) * w;
            if (cnt > 7u) a7 += float(X[xoff + size_t(7) * D + i]) * w;
        }
    }
    a0 = simd_sum(a0); if (lane == 0u) SC[(r0 + 0u) * E + ex] = a0;
    if (cnt > 1u) { a1 = simd_sum(a1); if (lane == 0u) SC[(r0 + 1u) * E + ex] = a1; }
    if (cnt > 2u) { a2 = simd_sum(a2); if (lane == 0u) SC[(r0 + 2u) * E + ex] = a2; }
    if (cnt > 3u) { a3 = simd_sum(a3); if (lane == 0u) SC[(r0 + 3u) * E + ex] = a3; }
    if (cnt > 4u) { a4 = simd_sum(a4); if (lane == 0u) SC[(r0 + 4u) * E + ex] = a4; }
    if (cnt > 5u) { a5 = simd_sum(a5); if (lane == 0u) SC[(r0 + 5u) * E + ex] = a5; }
    if (cnt > 6u) { a6 = simd_sum(a6); if (lane == 0u) SC[(r0 + 6u) * E + ex] = a6; }
    if (cnt > 7u) { a7 = simd_sum(a7); if (lane == 0u) SC[(r0 + 7u) * E + ex] = a7; }
}
