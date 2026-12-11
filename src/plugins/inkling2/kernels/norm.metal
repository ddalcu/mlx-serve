// Inkling 2: J streams of S rows, Y [J, S, D] f32 (or GATED: (1 - tanh(F)) * A + tanh(G) * MS), under their weighted
// RMS norms (weights NW0..NW2 [D], eps PR[0]). ONE_TG launches one TG per row so Y/A/MS/F/G are read once per row.
// VEC4 vectorizes GATED + ONE_TG over float4 columns and broadcasts compact A [1, S, D] across all J streams.
// With E > 0 also SCORES [S, E] f32 = router RT [E, D] f32 over X's first stream.
static_assert(!(ONE_TG && E > 0), "ONE_TG excludes router");
static_assert(!(GATED && E > 0), "GATED excludes router");
static_assert(!VEC4 || (GATED && ONE_TG && E == 0 && (D % 4 == 0) && ((D / 4) >= TG) && (((D / 4) % TG) == 0)), "VEC4 requires GATED + ONE_TG + TG dividing D/4");
const uint t = thread_position_in_threadgroup.x;
const uint e = thread_position_in_grid.x;
const uint row = thread_position_in_grid.y;
const uint S = GATED ? A_shape[1] : Y_shape[1];
const uint lane = thread_index_in_simdgroup;
const uint sg = t / 32;
constexpr uint NSG = TG / 32;
threadgroup float red[NSG * J];
// The streams' folds of the SIMD groups' partial sums, each by one thread in the order every thread used to run it.
threadgroup float fold[J];

if constexpr (VEC4) {
    constexpr uint D4 = D / 4;
    constexpr uint VE = D4 / TG;
    const bool a_compact = (A_shape[0] == 1);
    const device float4* a4 = (const device float4*)A;
    const device float4* ms4 = (const device float4*)MS;
    const device float4* f4 = (const device float4*)F;
    const device float4* g4 = (const device float4*)G;
    float ss[J];
    for (uint j = 0; j < J; j++) ss[j] = 0.0f;
    float4 mine[VE * J];
    for (uint k = 0; k < VE; k++) {
        const uint i4 = t + k * TG;
        const float4 a0 = a4[size_t(row) * D4 + i4];
        for (uint j = 0; j < J; j++) {
            const size_t idx4 = (size_t(j) * S + row) * D4 + i4;
            const float4 av = (a_compact || j == 0u) ? a0 : a4[idx4];
            const float4 y = (1.0f - precise::tanh(f4[idx4])) * av + precise::tanh(g4[idx4]) * ms4[idx4];
            mine[k * J + j] = y;
            ss[j] += metal::dot(y, y);
        }
    }
    for (uint j = 0; j < J; j++) {
        const float s = simd_sum(ss[j]);
        if (lane == 0) red[sg * J + j] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = t; j < J; j += TG) {
        float s = 0.0f;
        for (uint g = 0; g < NSG; g++) s += red[g * J + j];
        fold[j] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0; j < J; j++) ss[j] = metal::precise::rsqrt(fold[j] / float(D) + PR[0]);
    device vec<T, 4>* x4 = (device vec<T, 4>*)X;
    for (uint k = 0; k < VE; k++) {
        const uint i4 = t + k * TG;
        for (uint j = 0; j < J; j++) {
            const float4 nw = float4(j == 0 ? ((const device vec<T, 4>*)NW0)[i4] : (j == 1 ? ((const device vec<T, 4>*)NW1)[i4] : ((const device vec<T, 4>*)NW2)[i4]));
            x4[(size_t(j) * S + row) * D4 + i4] = vec<T, 4>(mine[k * J + j] * ss[j] * nw);
        }
    }
    return;
}

constexpr uint ELEMS = ONE_TG ? (D / TG) : 1;
float ss[J], mine[ELEMS * J];
for (uint j = 0; j < J; j++) ss[j] = 0.0f;
for (uint i = t, k = 0; i < D; i += TG, k++) {
    const uint dst = ONE_TG ? k * J : 0u;
    for (uint j = 0; j < J; j++) {
        const size_t idx = (size_t(j) * S + row) * D + i;
        const size_t a_idx = (GATED && A_shape[0] == 1) ? (size_t(row) * D + i) : idx;
        const float y = GATED ? ((1.0f - precise::tanh(F[idx])) * A[a_idx] + precise::tanh(G[idx]) * MS[idx]) : Y[idx];
        ss[j] += y * y;
        if (ONE_TG || i == e) mine[dst + j] = y;
    }
}
for (uint j = 0; j < J; j++) {
    ss[j] = simd_sum(ss[j]);
    if (lane == 0) red[sg * J + j] = ss[j];
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint j = t; j < J; j += TG) {
    float s = 0.0f;
    for (uint g = 0; g < NSG; g++) s += red[g * J + j];
    fold[j] = s;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint j = 0; j < J; j++) ss[j] = metal::precise::rsqrt(fold[j] / float(D) + PR[0]);
if constexpr (ONE_TG) {
    for (uint i = t, k = 0; i < D; i += TG, k++) {
        const uint src = k * J;
        for (uint j = 0; j < J; j++) {
            const float nw = float(j == 0 ? NW0[i] : (j == 1 ? NW1[i] : NW2[i]));
            X[(size_t(j) * S + row) * D + i] = T(mine[src + j] * ss[j] * nw);
        }
    }
    return;
}
if (e >= D) {
    const uint ex = (e - D) / 32;
    float dot = 0.0f;
    if (ex < E) for (uint i = lane; i < D; i += 32) dot += float(T(Y[row * D + i] * ss[0] * float(NW0[i]))) * float(RT[ex * D + i]);
    dot = simd_sum(dot);
    if (lane == 0 && ex < E) SCORES[row * E + ex] = dot;
    return;
}
for (uint j = 0; j < J; j++) {
    const float nw = float(j == 0 ? NW0[e] : (j == 1 ? NW1[e] : NW2[e]));
    X[(size_t(j) * S + row) * D + e] = T(mine[j] * ss[j] * nw);
}
