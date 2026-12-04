// Inkling 2, batched decode: one row a slot, each behind its own cache, read in one launch (up to 8 dense slots when
// BITS == 0, or 2 affine-quantized 4/8-bit KV slots when BITS > 0: k0..k1=k_q, v0..v1=v_q, k2..k3=k_scales,
// v2..v3=k_biases, k4..k5=v_scales, v4..v5=v_biases; 21 inputs + 2 outputs + 8 k*_strides = 31 buffers).
// grid (splits * 32 NSG, HKV, NS), threadgroup (32 NSG, 1, 1): slot z, KV head y, keys [first + x * kps, + kps) of
// that slot, its G = HQ / HKV query heads sharing each key's K/V read; SIMD groups take the keys in turn, a lane
// D / 32 columns (all of D under 32 lanes), f32 math.
// q [1, NS, HQ, D] and rel [1, NS, HQ, R] (T); sinks [1, NS, HQ] f32; GATE [NS * HQ * D] f32; sizes [11] i32 =
// { keys[0..8], kps, as_type<int>(scale), NS }. WINDOW > 0 keeps the keys fewer than WINDOW behind a row.
// DIRECT == 0: PART [splits, NS * HQ, D] and ML [splits, NS * HQ, 2] f32 as relsplit's.
// DIRECT == 1: single split writes gated OUT directly to PART [1, NS, HQ * D] (T), ML unused.
static_assert(BITS == 0 || BITS == 4 || BITS == 8, "BITS must be 0, 4, or 8");
static_assert(BITS == 0 || GS == 32 || GS == 64 || GS == 128, "GS must be 32, 64, or 128");
constexpr float LOG2E = 1.4426950408889634f;
constexpr int G = HQ / HKV;
constexpr int DL = (D + 31) / 32;
const int slot = threadgroup_position_in_grid.z;
const int kvh = threadgroup_position_in_grid.y;
const int split = threadgroup_position_in_grid.x;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int64_t head[8] = {k0_strides[1], k1_strides[1], k2_strides[1], k3_strides[1], k4_strides[1], k5_strides[1], k6_strides[1], k7_strides[1]};
const int64_t row[8] = {k0_strides[2], k1_strides[2], k2_strides[2], k3_strides[2], k4_strides[2], k5_strides[2], k6_strides[2], k7_strides[2]};
const int S = sizes[slot];
const int kps = sizes[8];
const float scale = as_type<float>(sizes[9]);
const int first = WINDOW > 0 ? max(0, S - WINDOW) : 0;
const int kbeg = first + split * kps;
const int kend = min(S, kbeg + kps);
const float qscale = scale * LOG2E;
float qv[G][DL], acc[G][DL], m[G], l[G];
for (int g = 0; g < G; g++) {
    const int h = kvh * G + g;
    if constexpr (D == 128) {
        const float4 q4 = float4(*(const device vec<T, 4>*)(q + (slot * HQ + h) * 128 + lane * 4)) * qscale;
        qv[g][0] = q4.x; qv[g][1] = q4.y; qv[g][2] = q4.z; qv[g][3] = q4.w;
        acc[g][0] = 0.0f; acc[g][1] = 0.0f; acc[g][2] = 0.0f; acc[g][3] = 0.0f;
    } else {
        for (int i = 0; i < DL; i++) {
            const int c = lane * DL + i;
            qv[g][i] = c < D ? float(q[(slot * HQ + h) * D + c]) * qscale : 0.0f;
            acc[g][i] = 0.0f;
        }
    }
    // A finite floor: a split with no key a row sees joins at weight 0.
    m[g] = -1e30f;
    l[g] = 0.0f;
    if (split == 0 && sg == 0) {
        m[g] = sinks[slot * HQ + h] * LOG2E;
        l[g] = 1.0f;
    }
}
const device T* kh = nullptr;
const device T* vh = nullptr;
const device uint* kqh = nullptr;
const device uint* vqh = nullptr;
const device ST* ksh = nullptr;
const device ST* kbh = nullptr;
const device ST* vsh = nullptr;
const device ST* vbh = nullptr;
size_t step = 0, ksstep = 0, vsstep = 0;
if constexpr (BITS == 0) {
    const device T* kp[8] = {(const device T*)k0, (const device T*)k1, (const device T*)k2, (const device T*)k3, (const device T*)k4, (const device T*)k5, (const device T*)k6, (const device T*)k7};
    const device T* vp[8] = {(const device T*)v0, (const device T*)v1, (const device T*)v2, (const device T*)v3, (const device T*)v4, (const device T*)v5, (const device T*)v6, (const device T*)v7};
    kh = kp[slot] + size_t(kvh) * head[slot];
    vh = vp[slot] + size_t(kvh) * head[slot];
    step = row[slot];
} else {
    const device uint* kqp[2] = {(const device uint*)k0, (const device uint*)k1};
    const device uint* vqp[2] = {(const device uint*)v0, (const device uint*)v1};
    const device ST* ksp[2] = {(const device ST*)k2, (const device ST*)k3};
    const device ST* kbp[2] = {(const device ST*)v2, (const device ST*)v3};
    const device ST* vsp[2] = {(const device ST*)k4, (const device ST*)k5};
    const device ST* vbp[2] = {(const device ST*)v4, (const device ST*)v5};
    kqh = kqp[slot] + size_t(kvh) * head[slot];
    vqh = vqp[slot] + size_t(kvh) * head[slot];
    ksh = ksp[slot] + size_t(kvh) * head[2 + slot];
    kbh = kbp[slot] + size_t(kvh) * head[2 + slot];
    vsh = vsp[slot] + size_t(kvh) * head[4 + slot];
    vbh = vbp[slot] + size_t(kvh) * head[4 + slot];
    step = row[slot];
    ksstep = row[2 + slot];
    vsstep = row[4 + slot];
}
for (int j = kbeg + int(sg); j < kend; j += NSG) {
    float kd[DL], vd[DL];
    if constexpr (BITS == 0) {
        if constexpr (D == 128) {
            const float4 k4 = float4(*(const device vec<T, 4>*)(kh + size_t(j) * step + lane * 4));
            const float4 v4 = float4(*(const device vec<T, 4>*)(vh + size_t(j) * step + lane * 4));
            kd[0] = k4.x; kd[1] = k4.y; kd[2] = k4.z; kd[3] = k4.w;
            vd[0] = v4.x; vd[1] = v4.y; vd[2] = v4.z; vd[3] = v4.w;
        } else {
            for (int i = 0; i < DL; i++) {
                const int c = lane * DL + i;
                kd[i] = c < D ? float(kh[size_t(j) * step + c]) : 0.0f;
                vd[i] = c < D ? float(vh[size_t(j) * step + c]) : 0.0f;
            }
        }
    } else if constexpr (D == 128) {
        const uint grp = (lane * 4u) / uint(GS);
        const float sk = float(ksh[size_t(j) * ksstep + grp]);
        const float bk = float(kbh[size_t(j) * ksstep + grp]);
        const float sv = float(vsh[size_t(j) * vsstep + grp]);
        const float bv = float(vbh[size_t(j) * vsstep + grp]);
        if constexpr (BITS == 8) {
            const uint kw = kqh[size_t(j) * step + lane];
            const uint vw = vqh[size_t(j) * step + lane];
            kd[0] = float(T(fma(float(kw & 0xFFu), sk, bk)));
            kd[1] = float(T(fma(float((kw >> 8) & 0xFFu), sk, bk)));
            kd[2] = float(T(fma(float((kw >> 16) & 0xFFu), sk, bk)));
            kd[3] = float(T(fma(float((kw >> 24) & 0xFFu), sk, bk)));
            vd[0] = float(T(fma(float(vw & 0xFFu), sv, bv)));
            vd[1] = float(T(fma(float((vw >> 8) & 0xFFu), sv, bv)));
            vd[2] = float(T(fma(float((vw >> 16) & 0xFFu), sv, bv)));
            vd[3] = float(T(fma(float((vw >> 24) & 0xFFu), sv, bv)));
        } else {
            const uint sh = (lane & 1u) * 16u;
            const uint kw = kqh[size_t(j) * step + (lane >> 1)] >> sh;
            const uint vw = vqh[size_t(j) * step + (lane >> 1)] >> sh;
            kd[0] = float(T(fma(float(kw & 0xFu), sk, bk)));
            kd[1] = float(T(fma(float((kw >> 4) & 0xFu), sk, bk)));
            kd[2] = float(T(fma(float((kw >> 8) & 0xFu), sk, bk)));
            kd[3] = float(T(fma(float((kw >> 12) & 0xFu), sk, bk)));
            vd[0] = float(T(fma(float(vw & 0xFu), sv, bv)));
            vd[1] = float(T(fma(float((vw >> 4) & 0xFu), sv, bv)));
            vd[2] = float(T(fma(float((vw >> 8) & 0xFu), sv, bv)));
            vd[3] = float(T(fma(float((vw >> 12) & 0xFu), sv, bv)));
        }
    } else {
        for (int i = 0; i < DL; i++) {
            const int c = int(lane) * DL + i;
            if (c < D) {
                const uint grp = uint(c) / uint(GS);
                const float sk = float(ksh[size_t(j) * ksstep + grp]);
                const float bk = float(kbh[size_t(j) * ksstep + grp]);
                const float sv = float(vsh[size_t(j) * vsstep + grp]);
                const float bv = float(vbh[size_t(j) * vsstep + grp]);
                const uint kw = kqh[size_t(j) * step + (BITS == 8 ? uint(c) / 4u : uint(c) / 8u)];
                const uint vw = vqh[size_t(j) * step + (BITS == 8 ? uint(c) / 4u : uint(c) / 8u)];
                const uint sh = BITS == 8 ? uint((c & 3) * 8) : uint((c & 7) * 4);
                const uint mask = BITS == 8 ? 0xFFu : 0xFu;
                kd[i] = float(T(fma(float((kw >> sh) & mask), sk, bk)));
                vd[i] = float(T(fma(float((vw >> sh) & mask), sv, bv)));
            } else {
                kd[i] = 0.0f;
                vd[i] = 0.0f;
            }
        }
    }
    const int d = S - 1 - j;
    for (int g = 0; g < G; g++) {
        float dot = 0.0f;
        for (int i = 0; i < DL; i++) dot += qv[g][i] * kd[i];
        float s = simd_sum(dot);
        if (d < R) s += float(rel[(slot * HQ + kvh * G + g) * R + d]) * LOG2E;
        const float mn = max(m[g], s);
        const float f = fast::exp2(m[g] - mn);
        const float p = fast::exp2(s - mn);
        l[g] = l[g] * f + p;
        for (int i = 0; i < DL; i++) acc[g][i] = acc[g][i] * f + p * vd[i];
        m[g] = mn;
    }
}
threadgroup float sm[NSG][G];
threadgroup float sl[NSG][G];
threadgroup float so[NSG][G][DL * 32];
for (int g = 0; g < G; g++) {
    if (lane == 0) {
        sm[sg][g] = m[g];
        sl[sg][g] = l[g];
    }
    for (int i = 0; i < DL; i++) so[sg][g][lane * DL + i] = acc[g][i];
}
threadgroup_barrier(mem_flags::mem_threadgroup);
// SIMD group g < G joins query head g's groups.
if (int(sg) < G) {
    const int g = sg;
    float mx = -INFINITY;
    for (int t = 0; t < NSG; t++) mx = max(mx, sm[t][g]);
    float ls = 0.0f;
    float os[DL];
    for (int i = 0; i < DL; i++) os[i] = 0.0f;
    for (int t = 0; t < NSG; t++) {
        const float w = fast::exp2(sm[t][g] - mx);
        ls += w * sl[t][g];
        for (int i = 0; i < DL; i++) os[i] += w * so[t][g][lane * DL + i];
    }
    if constexpr (DIRECT) {
        const size_t base = (size_t(slot) * HQ + kvh * G + g) * D;
        for (int i = 0; i < DL; i++) {
            const int c = lane * DL + i;
            if (c < D) {
                const T qv_o = T(os[i] / ls);
                ((device T*)PART)[base + c] = T(float(qv_o) * GATE[base + c]);
            }
        }
    } else {
        const int NS = sizes[10];
        const size_t at = (size_t(split) * NS + slot) * HQ + kvh * G + g;
        for (int i = 0; i < DL; i++) {
            const int c = lane * DL + i;
            if (c < D) ((device float*)PART)[at * D + c] = os[i];
        }
        if (lane == 0) {
            ML[at * 2] = mx;
            ML[at * 2 + 1] = ls;
        }
    }
}
