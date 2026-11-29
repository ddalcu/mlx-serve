// EXPERTS_I8: the row's MLP input `q8v` (this thread's D / TG elements, element t + k * TG, as X holds them) as int8
// in groups of 128: XQ [S, D] int8 = rint(x * 127 / amax), XS [S, D / 128] f32 = amax / 127 (0 for a zero group).
// Appended to a kernel that runs one threadgroup a row with every thread live (the barrier).
static_assert(D % 128 == 0 && TG % 32 == 0 && D % TG == 0, "128-groups of whole SIMD groups");
threadgroup float i8_amax[D / 32];
for (uint k = 0; k < D / TG; k++) {
    const float a = simd_max(metal::abs(q8v[k]));
    if (lane == 0) i8_amax[(t + k * TG) / 32] = a;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint k = 0; k < D / TG; k++) {
    const uint i = t + k * TG;
    const uint gi = i / 128;
    const float am = max(max(i8_amax[4 * gi], i8_amax[4 * gi + 1]), max(i8_amax[4 * gi + 2], i8_amax[4 * gi + 3]));
    const float inv = am > 0.0f ? 127.0f / am : 0.0f;
    XQ[row * D + i] = int8_t(clamp(rint(q8v[k] * inv), -127.0f, 127.0f));
    if (i % 128 == 0) XS[row * (D / 128) + gi] = am / 127.0f;
}
