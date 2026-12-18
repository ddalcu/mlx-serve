#pragma clang fp contract(off) reassociate(off)
// One SIMD group per 128 BF16s. Store 32 little-endian words, then the F32 scale bits.
const uint lane = thread_index_in_simdgroup;
const uint b = thread_position_in_grid.y;
const uint2 raw = *(const device uint2*)(x + b * 128 + lane * 4);
const float4 v(fp8r_bf_lo(raw.x), fp8r_bf_hi(raw.x), fp8r_bf_lo(raw.y), fp8r_bf_hi(raw.y));
if (simd_any(any((as_type<uint4>(v) & 0x7f800000u) == 0x7f800000u))) {
    y[b * 33 + lane] = 0u;
    if (lane == 0) y[b * 33 + 32] = 0x7fc00000u;
    return;
}
const float2 p = max(abs(v.xy), abs(v.zw));
const float a = max(simd_max(max(p.x, p.y)), 1e-10f);
// Correct reciprocal-multiply division before the E4M3 tie decision.
const float s0 = a * (1.0f / 448.0f);
const float s = fma(fma(-s0, 448.0f, a), 1.0f / 448.0f, s0);
const float inv = 1.0f / s;
uint word = 0;
for (uint j = 0; j < 4; ++j) {
    const float z = abs(v[j]);
    const float q = z * inv;
    const float m = min(448.0f, fma(fma(-q, s, z), inv, q));
    const uint bits = as_type<uint>(m);
    const uint normal = ((bits + 0x7ffffu + ((bits >> 20) & 1u)) >> 20) - (120u << 3);
    const uint code = m < 0x1p-6f ? uint(rint(m * 512.0f)) : normal;
    word |= (code | ((as_type<uint>(v[j]) >> 24) & 128u)) << (8 * j);
}
y[b * 33 + lane] = word;
if (lane == 0) y[b * 33 + 32] = as_type<uint>(s);
#undef kernel
