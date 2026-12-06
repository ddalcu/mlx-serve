// Inkling 2: NAX wide-prefill gated RMS norm for J streams of S rows (float4 vectorized, 1 TG per row).
// Justified new NAX kernel family: keeps M1-M4 `norm.metal` byte-identical while vectorizing A/MS/F/G/X as 128-bit
// float4 loads/stores and loading compact broadcast A [1, S, D] from `pre_nax` once into registers across all J streams.
// A [JA, S, D] f32 (JA = 1 broadcasts across J, or JA = J), MS [>= J, S, D] f32, F, G [J, S, D] f32,
// NW0..NW2 [D], PR [1] f32 ({ eps }).
// grid (TG, S, 1), threadgroup (TG, 1, 1); D % 4 == 0, TG multiple of 32 dividing D / 4.
// X [J, S, D] (T).
const uint t = thread_position_in_threadgroup.x;
const uint row = thread_position_in_grid.y;
const uint S = F_shape[1];
const bool broad_a = (A_shape[0] == 1);
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
constexpr uint D4 = D / 4;
constexpr uint ELEMS = D4 / TG;
constexpr uint NSG = TG / 32;

threadgroup float red[NSG * J];
threadgroup float rs_tg[J];

float ss[J];
for (uint j = 0; j < J; j++) ss[j] = 0.0f;
float4 yv[ELEMS * J];

#pragma clang loop unroll(full)
for (uint k = 0; k < ELEMS; k++) {
    const uint i4 = t + k * TG;
    const float4 a0 = broad_a ? ((const device float4*)A)[size_t(row) * D4 + i4] : float4(0.0f);
#pragma clang loop unroll(full)
    for (uint j = 0; j < J; j++) {
        const size_t idx4 = (size_t(j) * S + row) * D4 + i4;
        const float4 av = broad_a ? a0 : ((const device float4*)A)[idx4];
        const float4 fv = ((const device float4*)F)[idx4];
        const float4 gv = ((const device float4*)G)[idx4];
        const float4 mv = ((const device float4*)MS)[idx4];
        const float4 y = metal::fma(metal::precise::tanh(gv), mv, (float4(1.0f) - metal::precise::tanh(fv)) * av);
        yv[k * J + j] = y;
        ss[j] += metal::dot(y, y);
    }
}

#pragma clang loop unroll(full)
for (uint j = 0; j < J; j++) {
    const float s = simd_sum(ss[j]);
    if (lane == 0) red[sg * J + j] = s;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (t < J) {
    float s = 0.0f;
    for (uint g = 0; g < NSG; g++) s += red[g * J + t];
    rs_tg[t] = metal::precise::rsqrt(s / float(D) + PR[0]);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma clang loop unroll(full)
for (uint k = 0; k < ELEMS; k++) {
    const uint i4 = t + k * TG;
    const uint i = i4 * 4;
#pragma clang loop unroll(full)
    for (uint j = 0; j < J; j++) {
        const float4 nw = (j == 0) ? float4(float(NW0[i + 0]), float(NW0[i + 1]), float(NW0[i + 2]), float(NW0[i + 3]))
                        : (j == 1) ? float4(float(NW1[i + 0]), float(NW1[i + 1]), float(NW1[i + 2]), float(NW1[i + 3]))
                                   : float4(float(NW2[i + 0]), float(NW2[i + 1]), float(NW2[i + 2]), float(NW2[i + 3]));
        ((device vec<T, 4>*)X)[(size_t(j) * S + row) * D4 + i4] = vec<T, 4>(yv[k * J + j] * rs_tg[j] * nw);
    }
}
