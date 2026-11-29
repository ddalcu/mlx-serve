// Inkling 2, one row behind a long cache: the read split over the keys, each threadgroup a split of one KV head's keys
// with the G = HQ / HKV query heads of that KV head together, so a K and V row crosses the bus once (MLX's 2-pass read
// takes a key a SIMD step per query head). grid (splits * 32 * NSG, HKV, 1), threadgroup (32 * NSG, 1, 1). A key row
// is HL = D / 8 lanes of 8 elements (two 64-bit loads a lane); a SIMD group reads KPL = 32 / HL keys a load and U
// loads a step, NSG SIMD groups the split's keys in turn: stream (SIMD group, part) takes keys
// kbeg + sg * KPL + part + t * NSG * KPL, its online softmax a block of U keys at a time; the streams join in the
// threadgroup, max first.
// q [1, HQ, 1, D] (T, contiguous), k and v [1, HKV, ., D] (T, any strides over a unit last axis), bias [1, HQ, 1, S]
// (T, contiguous) the row's additive bias, read at the last R keys only (prep leaves zero before them), sinks [HQ] (T).
// S = k's keys; a split takes KPS of them, `splitKps(S, 1)` in kernels.zig (the host sizes the grid with it). PART
// [splits, HQ, D] f32 = the unnormalised sums, ML [splits, HQ, 2] f32 = each head's max (log2 units) and sum:
// relsplit's layout, which relcomb joins. The first split's first stream starts each head from its sink. A key past
// the split's end reads the split's first row at weight 0.
constexpr float LOG2E = 1.4426950408889634f;
constexpr int G = HQ / HKV;
constexpr int DL = 8;
constexpr int HL = D / DL;
constexpr int KPL = 32 / HL;
constexpr int U = 4;
const int S = k_shape[2];
// splitKps(S, 1): at most 128 splits, each a multiple of 32 keys and at least the base for S.
const int KPS_BASE = S <= 1040 ? 64 : (S <= 4096 ? 128 : (S <= 16384 ? 256 : 512));
const int KPS = max(KPS_BASE, (((S + 127) / 128 + 31) / 32) * 32);
const int split = int(threadgroup_position_in_grid.x);
const int kvh = int(threadgroup_position_in_grid.y);
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = thread_position_in_threadgroup.x;
const int part = int(lane) / HL;
const int dl = (int(lane) % HL) * DL;
const float qs = scale * LOG2E;

float qv[G][DL];
for (int g = 0; g < G; g++) {
    const device T* qp = q + (kvh * G + g) * D + dl;
    for (int i = 0; i < DL; i++) qv[g][i] = float(qp[i]) * qs;
}
const bool sinker = split == 0 && sg == 0 && part == 0;
float m[G], l[G], o[G][DL];
for (int g = 0; g < G; g++) {
    m[g] = sinker ? float(sinks[kvh * G + g]) * LOG2E : -1e30f;
    l[g] = sinker ? 1.0f : 0.0f;
    for (int i = 0; i < DL; i++) o[g][i] = 0.0f;
}

const int kbeg = split * KPS;
const int kend = min(S, kbeg + KPS);
const device T* kb = k + kvh * k_strides[1] + dl;
const device T* vb = v + kvh * v_strides[1] + dl;
const int64_t kr = k_strides[2];
const int64_t vr = v_strides[2];
constexpr int STEP = NSG * KPL;
// Every lane of a SIMD group runs the same steps (the shuffles need them all); a key past the end is masked.
for (int jb = kbeg + int(sg) * KPL; jb < kend; jb += STEP * U) {
    const int j0 = jb + part;
    vec<T, 4> kx[U][2], vx[U][2];
    for (int u = 0; u < U; u++) {
        const int j = j0 + u * STEP;
        const int jj = j < kend ? j : kbeg;
        const device vec<T, 4>* kp = (const device vec<T, 4>*)(kb + jj * kr);
        const device vec<T, 4>* vp = (const device vec<T, 4>*)(vb + jj * vr);
        kx[u][0] = kp[0];
        kx[u][1] = kp[1];
        vx[u][0] = vp[0];
        vx[u][1] = vp[1];
    }
    float sc[U][G];
    for (int u = 0; u < U; u++) {
        const int j = j0 + u * STEP;
        const int dist = S - 1 - j;
        for (int g = 0; g < G; g++) {
            float d = 0.0f;
            for (int i = 0; i < 4; i++) d += qv[g][i] * float(kx[u][0][i]);
            for (int i = 0; i < 4; i++) d += qv[g][4 + i] * float(kx[u][1][i]);
            for (ushort off = HL / 2; off > 0; off /= 2) d += simd_shuffle_xor(d, off);
            const float b = (j < kend && dist < R) ? float(bias[(kvh * G + g) * S + j]) * LOG2E : 0.0f;
            sc[u][g] = j < kend ? d + b : -INFINITY;
        }
    }
    for (int g = 0; g < G; g++) {
        float mx = m[g];
        for (int u = 0; u < U; u++) mx = max(mx, sc[u][g]);
        const float f = fast::exp2(m[g] - mx);
        l[g] *= f;
        for (int i = 0; i < DL; i++) o[g][i] *= f;
        for (int u = 0; u < U; u++) {
            const float p = fast::exp2(sc[u][g] - mx);
            l[g] += p;
            for (int i = 0; i < 4; i++) o[g][i] += p * float(vx[u][0][i]);
            for (int i = 0; i < 4; i++) o[g][4 + i] += p * float(vx[u][1][i]);
        }
        m[g] = mx;
    }
}

// The streams join, max first: the SIMD group's parts (lanes HL apart hold the same dims), then the groups.
for (ushort off = HL; off < 32; off *= 2) {
    for (int g = 0; g < G; g++) {
        const float mo = simd_shuffle_xor(m[g], off);
        const float lo = simd_shuffle_xor(l[g], off);
        float oo[DL];
        for (int i = 0; i < DL; i++) oo[i] = simd_shuffle_xor(o[g][i], off);
        const float mn = max(m[g], mo);
        const float fa = fast::exp2(m[g] - mn);
        const float fb = fast::exp2(mo - mn);
        l[g] = l[g] * fa + lo * fb;
        for (int i = 0; i < DL; i++) o[g][i] = o[g][i] * fa + oo[i] * fb;
        m[g] = mn;
    }
}
threadgroup float tm[NSG * G];
threadgroup float tl[NSG * G];
threadgroup float to[NSG * G * D];
if (part == 0) {
    for (int g = 0; g < G; g++) {
        if (lane == 0) {
            tm[sg * G + g] = m[g];
            tl[sg * G + g] = l[g];
        }
        for (int i = 0; i < DL; i++) to[(sg * G + g) * D + dl + i] = o[g][i];
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint e = tid; e < uint(G * D); e += uint(NSG * 32)) {
    const uint g = e / D;
    const uint dd = e % D;
    float mx = -1e30f;
    for (int s = 0; s < NSG; s++) mx = max(mx, tm[s * G + g]);
    float num = 0.0f;
    float den = 0.0f;
    for (int s = 0; s < NSG; s++) {
        const float w = fast::exp2(tm[s * G + g] - mx);
        num += w * to[(s * G + g) * D + dd];
        den += w * tl[s * G + g];
    }
    const uint hq = uint(kvh * G) + g;
    PART[(size_t(split) * HQ + hq) * D + dd] = num;
    if (dd == 0) {
        ML[(size_t(split) * HQ + hq) * 2] = mx;
        ML[(size_t(split) * HQ + hq) * 2 + 1] = den;
    }
}
