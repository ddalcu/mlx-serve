// Inkling 2 NAX quantized-KV multi-lane verify attention: up to 3 quantized lanes per launch (kq/ks/kb/vq/vs/vb per
// lane; 30 Metal buffers <= 31 using capacity strides in sizes), 2..16 rows per lane with HALF_Q (L <= 8) skipping the
// dead upper half of the 16-row NAX tile, BITS = 4|8 and GS = 32|64|128.
// grid (splits * 32 * G, HKV, here), threadgroup (32 * G, 1, 1): G = HQ / HKV SIMD groups walk the same K/V tiles
// of one KV head of lane z, reading the lane's L rows from stacked projections.
// q [1, LI, HQ, D] (T, contiguous), own_k, own_v [1, HKV, LI, D] (T, contiguous, unread when SC == S),
// rel [1, LI, HQ, R] (T, contiguous), sinks [1, LI, HQ] (T), GATE [LI * HQ * D] f32, TMETA [LI, 2] i32,
// sizes [30] i32 = { per lane (3): L (0 = unused), S, first, SC, offset, row_in, row_out, cap; then kps, log_n_floor,
// LT, LI, as_int(scale), as_int(log_alpha) }.
// DIRECT == 0: PART [splits, LT, HQ, D] f32, ML [splits, LT, HQ, 2] f32.
// DIRECT == 1 (splits == 1): OUT [1, LT, HQ * D] (T), normalised and gated in place.
using ext = metal::dextents<int32_t, 2>;
using strides = metal::array<int32_t, 2>;
using dtensor = metal::tensor<device T, ext, metal::tensor_inline>;
using ttensor = metal::tensor<threadgroup T, ext, metal::tensor_inline>;
constexpr int BK = 32;
constexpr float LOG2E = 1.4426950408889634f;
constexpr int G = HQ / HKV;
constexpr int W8 = D / 8;
constexpr int NT = 32 * G;
constexpr int Q_W = D / (32 / BITS);
constexpr int SC_W = D / GS;
const int zl = int(threadgroup_position_in_grid.z);
const int L = sizes[zl * 8];
if (L == 0) return;
const int S = sizes[zl * 8 + 1];
const int first = sizes[zl * 8 + 2];
const int SC = sizes[zl * 8 + 3];
const int offset = sizes[zl * 8 + 4];
const int row_in = sizes[zl * 8 + 5];
const int row_out = sizes[zl * 8 + 6];
const int cap = sizes[zl * 8 + 7];
const int kps = sizes[24];
const int log_n_floor = sizes[25];
const int LT = sizes[26];
const int LI = sizes[27];
const int split = int(threadgroup_position_in_grid.x);
const int kvh = int(threadgroup_position_in_grid.y);
const int tid = int(thread_position_in_threadgroup.x);
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int head = kvh * G + int(sg);
const short fm = ((lane >> 2) & 4) | ((lane >> 1) & 3);
const short fn = (((lane >> 2) & 2) | (lane & 1)) * 4;
const float sc = as_type<float>(sizes[28]) * LOG2E;
const float log_alpha = as_type<float>(sizes[29]);

const int ra = fm, rb = fm + 8;
const bool oka = ra < L;
const bool okb = (HALF_Q == 0) && (rb < L);
int da = ra, db = rb;
uint ma = 0xFFFFFFFFu, mb = 0xFFFFFFFFu;
if constexpr (TREE) {
    if (oka) { da = TMETA[(row_in + ra) * 2]; ma = uint(TMETA[(row_in + ra) * 2 + 1]); }
    if constexpr (HALF_Q == 0) {
        if (okb) { db = TMETA[(row_in + rb) * 2]; mb = uint(TMETA[(row_in + rb) * 2 + 1]); }
    }
}
const int dga = S - L + da, dgb = S - L + db;

float tau[2] = {1.0f, 1.0f};
if constexpr (GLOBAL) {
    const int ta = offset + 1 + da;
    if (oka && ta > log_n_floor) tau[0] = 1.0f + log_alpha * metal::log(float(ta) / float(log_n_floor));
    if constexpr (HALF_Q == 0) {
        const int tb = offset + 1 + db;
        if (okb && tb > log_n_floor) tau[1] = 1.0f + log_alpha * metal::log(float(tb) / float(log_n_floor));
    }
}

dtensor tQ((device T*)q + size_t(row_in) * HQ * D + head * D, ext(D, L), strides{1, HQ * D});
constexpr auto dqk = matmul2d_descriptor(16, BK, D, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
constexpr auto dpv = matmul2d_descriptor(16, D, BK, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<dqk, metal::execution_simdgroup> qk;
matmul2d<dpv, metal::execution_simdgroup> pv;

auto Qc = qk.template get_left_input_cooperative_tensor<T, T, float>();
if (L == 16) Qc.load(tQ.template slice<D, 16>(0, 0)); else Qc.load(tQ.slice(0, 0));
using qct_t = metal::remove_addrspace_t<decltype(Qc)>;
using kslice_t = decltype(tQ.template slice<D, BK>(0, 0));
using vslice_t = decltype(tQ.template slice<D, BK>(0, 0));
using pct_t = decltype(pv.template get_left_input_cooperative_tensor<T, T, float>(
    metal::declval<thread decltype(qk.template get_destination_cooperative_tensor<qct_t, kslice_t, T>())&>()));
auto Oc = pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<pct_t>, vslice_t, float>();
#pragma clang loop unroll(full)
for (uint16_t i = 0; i < Oc.get_capacity(); i++) Oc[i] = 0;

float m[2] = {-1e30f, -1e30f};
float den[2] = {0.0f, 0.0f};
if (split == 0) {
    if (oka) {
        m[0] = float(sinks[(row_in + ra) * sinks_strides[1] + head * sinks_strides[2]]) * LOG2E;
        den[0] = 1.0f;
    }
    if constexpr (HALF_Q == 0) {
        if (okb) {
            m[1] = float(sinks[(row_in + rb) * sinks_strides[1] + head * sinks_strides[2]]) * LOG2E;
            den[1] = 1.0f;
        }
    }
}

const float stau[2] = {sc * tau[0], sc * tau[1]};
const device T* biasa = rel + (size_t(row_in + (oka ? ra : 0)) * HQ + head) * R;
const device T* biasb = (HALF_Q == 0) ? (rel + (size_t(row_in + (okb ? rb : 0)) * HQ + head) * R) : biasa;
const int kbeg = first + split * kps;
const int kend = metal::min(S, kbeg + kps);

// Separate K/V staging tiles (16 KB at D=128) keep barriers at 2 per tile; V dequant runs after softmax so Sc is dead.
threadgroup vec<T, 8> Ks_v[BK * W8];
threadgroup vec<T, 8> Vs_v[BK * W8];

#define MSV_DEQUANT_ELEM(OUT_V, QH, SH, BH, ROW_I, C8, G_I) \
    do { \
        const float sc_v = float((SH)[size_t(ROW_I) * SC_W + (G_I)]); \
        const float bi_v = float((BH)[size_t(ROW_I) * SC_W + (G_I)]); \
        if constexpr (BITS == 8) { \
            const uint2 w2 = ((const device uint2*)(QH))[size_t(ROW_I) * (Q_W / 2) + (C8)]; \
            const float4 f0 = fma(float4(as_type<uchar4>(w2.x)), sc_v, bi_v); \
            const float4 f1 = fma(float4(as_type<uchar4>(w2.y)), sc_v, bi_v); \
            (OUT_V) = vec<T, 8>(T(f0.x), T(f0.y), T(f0.z), T(f0.w), T(f1.x), T(f1.y), T(f1.z), T(f1.w)); \
        } else { \
            const uint w = (QH)[size_t(ROW_I) * Q_W + (C8)]; \
            const float4 f0 = fma(float4((w) & 0xFu, (w >> 4) & 0xFu, (w >> 8) & 0xFu, (w >> 12) & 0xFu), sc_v, bi_v); \
            const float4 f1 = fma(float4((w >> 16) & 0xFu, (w >> 20) & 0xFu, (w >> 24) & 0xFu, (w >> 28) & 0xFu), sc_v, bi_v); \
            (OUT_V) = vec<T, 8>(T(f0.x), T(f0.y), T(f0.z), T(f0.w), T(f1.x), T(f1.y), T(f1.z), T(f1.w)); \
        } \
    } while (false)

#define MSV_DEQUANT_TILE(DST, QH, SH, BH, FULL_TILE) \
    if constexpr (NT % W8 == 0) { \
        constexpr int R_STEP = NT / W8; \
        const int r0 = tid / W8; \
        const int c8 = tid % W8; \
        const int gi = (c8 * 8) / GS; \
        if (FULL_TILE) { \
            for (int r = r0; r < BK; r += R_STEP) { \
                vec<T, 8> out; \
                MSV_DEQUANT_ELEM(out, QH, SH, BH, ki + r, c8, gi); \
                (DST)[r * W8 + c8] = out; \
            } \
        } else { \
            for (int r = r0; r < BK; r += R_STEP) { \
                vec<T, 8> out = vec<T, 8>(T(0)); \
                const int row_idx = ki + r; \
                if (row_idx < c_end) MSV_DEQUANT_ELEM(out, QH, SH, BH, row_idx, c8, gi); \
                (DST)[r * W8 + c8] = out; \
            } \
        } \
    } else { \
        for (int e = tid; e < BK * W8; e += NT) { \
            const int r = e / W8; \
            const int c8 = e % W8; \
            const int row_idx = ki + r; \
            vec<T, 8> out = vec<T, 8>(T(0)); \
            if (FULL_TILE || row_idx < c_end) MSV_DEQUANT_ELEM(out, QH, SH, BH, row_idx, c8, (c8 * 8) / GS); \
            (DST)[e] = out; \
        } \
    }

// 1. Cached quantized keys [kbeg, min(kend, SC))
const int c_end = metal::min(kend, SC);
if (kbeg < c_end) {
    const device uint* kqp[3] = {(const device uint*)kq0, (const device uint*)kq1, (const device uint*)kq2};
    const device ST* ksp[3] = {(const device ST*)ks0, (const device ST*)ks1, (const device ST*)ks2};
    const device ST* kbp[3] = {(const device ST*)kb0, (const device ST*)kb1, (const device ST*)kb2};
    const device uint* vqp[3] = {(const device uint*)vq0, (const device uint*)vq1, (const device uint*)vq2};
    const device ST* vsp[3] = {(const device ST*)vs0, (const device ST*)vs1, (const device ST*)vs2};
    const device ST* vbp[3] = {(const device ST*)vb0, (const device ST*)vb1, (const device ST*)vb2};
    const size_t q_head = size_t(kvh) * size_t(cap) * Q_W;
    const size_t s_head = size_t(kvh) * size_t(cap) * SC_W;
    const device uint* kqh = kqp[zl] + q_head;
    const device ST* ksh = ksp[zl] + s_head;
    const device ST* kbh = kbp[zl] + s_head;
    const device uint* vqh = vqp[zl] + q_head;
    const device ST* vsh = vsp[zl] + s_head;
    const device ST* vbh = vbp[zl] + s_head;

    ttensor tKs((threadgroup T*)Ks_v, ext(D, BK));
    ttensor tVs((threadgroup T*)Vs_v, ext(D, BK));

    for (int ki = kbeg; ki < c_end; ki += BK) {
        const bool full = (ki + BK <= c_end);
        auto Sc = qk.template get_destination_cooperative_tensor<qct_t, kslice_t, float>();
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < Sc.get_capacity(); i++) Sc[i] = 0;
        MSV_DEQUANT_TILE(Ks_v, kqh, ksh, kbh, full);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        { auto ks = tKs.template slice<D, BK>(0, 0); qk.run(Qc, ks, Sc); }

        const bool plain = full && (ki + BK - 1 <= (S - L) - R) && (WINDOW == 0 || ki >= S - WINDOW);
        float mx_[2] = {m[0], m[1]}, f[2], sum[2] = {0.0f, 0.0f};
        if (plain) {
#pragma clang loop unroll(full)
            for (int i = 0; i < BK / 2; i++) {
                const int h = (i / 4) % 2;
                if constexpr (HALF_Q != 0) {
                    if (h != 0) continue;
                }
                const float e = (h ? okb : oka) ? (Sc[i] * stau[h]) : -INFINITY;
                Sc[i] = e;
                mx_[h] = metal::max(mx_[h], e);
            }
        } else {
#pragma clang loop unroll(full)
            for (int i = 0; i < BK / 2; i++) {
                const int h = (i / 4) % 2;
                if constexpr (HALF_Q != 0) {
                    if (h != 0) continue;
                }
                const bool okr = h ? okb : oka;
                const int col = ki + (i / 8) * 16 + fn + i % 4;
                const int dist = (h ? dgb : dga) - col;
                const bool ok = okr && col < c_end && dist >= 0 && (WINDOW == 0 || dist < WINDOW);
                float e = -INFINITY;
                if (ok) {
                    const float b = dist < R ? float((h ? biasb : biasa)[dist]) * LOG2E : 0.0f;
                    e = (Sc[i] * sc + b) * tau[h];
                }
                Sc[i] = e;
                mx_[h] = metal::max(mx_[h], e);
            }
        }
        mx_[0] = metal::max(mx_[0], simd_shuffle_xor(mx_[0], 1));
        mx_[0] = metal::max(mx_[0], simd_shuffle_xor(mx_[0], 8));
        f[0] = fast::exp2(m[0] - mx_[0]);
        m[0] = mx_[0];
        if constexpr (HALF_Q == 0) {
            mx_[1] = metal::max(mx_[1], simd_shuffle_xor(mx_[1], 1));
            mx_[1] = metal::max(mx_[1], simd_shuffle_xor(mx_[1], 8));
            f[1] = fast::exp2(m[1] - mx_[1]);
            m[1] = mx_[1];
        }
        auto Ph = qk.template get_destination_cooperative_tensor<qct_t, kslice_t, T>();
#pragma clang loop unroll(full)
        for (int i = 0; i < BK / 2; i++) {
            const int h = (i / 4) % 2;
            if constexpr (HALF_Q != 0) {
                if (h != 0) { Ph[i] = T(0); continue; }
            }
            const float p = fast::exp2(Sc[i] - mx_[h]);
            Ph[i] = T(p);
            sum[h] += p;
        }
        sum[0] += simd_shuffle_xor(sum[0], 1);
        sum[0] += simd_shuffle_xor(sum[0], 8);
        den[0] = den[0] * f[0] + sum[0];
        if constexpr (HALF_Q == 0) {
            sum[1] += simd_shuffle_xor(sum[1], 1);
            sum[1] += simd_shuffle_xor(sum[1], 8);
            den[1] = den[1] * f[1] + sum[1];
        }
#pragma clang loop unroll(full)
        for (int i = 0; i < D / 2; i++) {
            const int h = (i / 4) % 2;
            if constexpr (HALF_Q != 0) {
                if (h != 0) continue;
            }
            Oc[i] *= f[h];
        }
        auto Pc = pv.template get_left_input_cooperative_tensor<T, T, float>(Ph);
        MSV_DEQUANT_TILE(Vs_v, vqh, vsh, vbh, full);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        { auto vs = tVs.template slice<D, BK>(0, 0); pv.run(Pc, vs, Oc); }
    }
}
#undef MSV_DEQUANT_TILE
#undef MSV_DEQUANT_ELEM

// 2. Own dense verify keys [max(kbeg, SC), kend) (at most 16 keys: one NAX tile)
const int o_beg = metal::max(kbeg, SC);
if (o_beg < kend) {
    const int n_own = S - SC;
    const size_t own_off = (size_t(kvh) * size_t(LI) + size_t(row_in)) * D;
    dtensor tKb((device T*)own_k + own_off, ext(D, n_own), strides{1, D});
    dtensor tVb((device T*)own_v + own_off, ext(D, n_own), strides{1, D});
    for (int ki = o_beg; ki < kend; ki += BK) {
        const int off = ki - SC;
        auto Sc = qk.template get_destination_cooperative_tensor<qct_t, kslice_t, float>();
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < Sc.get_capacity(); i++) Sc[i] = 0;
        { auto ks = tKb.slice(0, off); qk.run(Qc, ks, Sc); }

        float mx_[2] = {m[0], m[1]}, f[2], sum[2] = {0.0f, 0.0f};
#pragma clang loop unroll(full)
        for (int i = 0; i < BK / 2; i++) {
            const int h = (i / 4) % 2;
            if constexpr (HALF_Q != 0) {
                if (h != 0) continue;
            }
            const int col = ki + (i / 8) * 16 + fn + i % 4;
            int dist;
            bool anc = true;
            if constexpr (TREE) {
                const int kc = col - SC;
                const int kdepth = (kc >= 0 && kc < L) ? TMETA[(row_in + kc) * 2] : kc;
                anc = (kc >= 0 && kc < L) && ((((h ? mb : ma) >> kc) & 1u) != 0u);
                dist = (h ? db : da) - kdepth;
            } else {
                dist = (h ? dgb : dga) - col;
            }
            const bool ok = (h ? okb : oka) && col < kend && anc && dist >= 0 && (WINDOW == 0 || dist < WINDOW);
            float e = -INFINITY;
            if (ok) {
                const float b = dist < R ? float((h ? biasb : biasa)[dist]) * LOG2E : 0.0f;
                e = (Sc[i] * sc + b) * tau[h];
            }
            Sc[i] = e;
            mx_[h] = metal::max(mx_[h], e);
        }
        mx_[0] = metal::max(mx_[0], simd_shuffle_xor(mx_[0], 1));
        mx_[0] = metal::max(mx_[0], simd_shuffle_xor(mx_[0], 8));
        f[0] = fast::exp2(m[0] - mx_[0]);
        m[0] = mx_[0];
        if constexpr (HALF_Q == 0) {
            mx_[1] = metal::max(mx_[1], simd_shuffle_xor(mx_[1], 1));
            mx_[1] = metal::max(mx_[1], simd_shuffle_xor(mx_[1], 8));
            f[1] = fast::exp2(m[1] - mx_[1]);
            m[1] = mx_[1];
        }
        auto Ph = qk.template get_destination_cooperative_tensor<qct_t, kslice_t, T>();
#pragma clang loop unroll(full)
        for (int i = 0; i < BK / 2; i++) {
            const int h = (i / 4) % 2;
            if constexpr (HALF_Q != 0) {
                if (h != 0) { Ph[i] = T(0); continue; }
            }
            const float p = fast::exp2(Sc[i] - mx_[h]);
            Ph[i] = T(p);
            sum[h] += p;
        }
        sum[0] += simd_shuffle_xor(sum[0], 1);
        sum[0] += simd_shuffle_xor(sum[0], 8);
        den[0] = den[0] * f[0] + sum[0];
        if constexpr (HALF_Q == 0) {
            sum[1] += simd_shuffle_xor(sum[1], 1);
            sum[1] += simd_shuffle_xor(sum[1], 8);
            den[1] = den[1] * f[1] + sum[1];
        }
#pragma clang loop unroll(full)
        for (int i = 0; i < D / 2; i++) {
            const int h = (i / 4) % 2;
            if constexpr (HALF_Q != 0) {
                if (h != 0) continue;
            }
            Oc[i] *= f[h];
        }
        auto Pc = pv.template get_left_input_cooperative_tensor<T, T, float>(Ph);
        { auto vs = tVb.slice(0, off); pv.run(Pc, vs, Oc); }
    }
}

if constexpr (DIRECT) {
    const float inv[2] = {1.0f / den[0], (HALF_Q == 0) ? (1.0f / den[1]) : 0.0f};
    using gtensor = metal::tensor<device float, ext, metal::tensor_inline>;
    gtensor tG((device float*)GATE + size_t(row_in) * HQ * D + head * D, ext(D, L), strides{1, HQ * D});
    auto Gc = pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<pct_t>, vslice_t, float>();
    if (L == 16) Gc.load(tG.template slice<D, 16>(0, 0)); else Gc.load(tG.slice(0, 0));
    auto Oh = pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<pct_t>, vslice_t, T>();
#pragma clang loop unroll(full)
    for (int i = 0; i < D / 2; i++) {
        const int h = (i / 4) % 2;
        if constexpr (HALF_Q != 0) {
            if (h != 0) { Oh[i] = T(0); continue; }
        }
        Oh[i] = T(float(T(Oc[i] * inv[h])) * Gc[i]);
    }
    dtensor tO((device T*)OUT + size_t(row_out) * HQ * D + head * D, ext(D, L), strides{1, HQ * D});
    if (L == 16) { auto os = tO.template slice<D, 16>(0, 0); Oh.store(os); }
    else { auto os = tO.slice(0, 0); Oh.store(os); }
} else {
    using ptensor = metal::tensor<device float, ext, metal::tensor_inline>;
    ptensor tP(PART + (size_t(split) * LT + row_out) * HQ * D + head * D, ext(D, L), strides{1, HQ * D});
    if (L == 16) { auto ps = tP.template slice<D, 16>(0, 0); Oc.store(ps); }
    else { auto ps = tP.slice(0, 0); Oc.store(ps); }
    if (fn == 0) {
        if (oka) {
            const size_t at = (size_t(split) * LT + row_out + ra) * HQ + head;
            ML[at * 2] = m[0];
            ML[at * 2 + 1] = den[0];
        }
        if constexpr (HALF_Q == 0) {
            if (okb) {
                const size_t at = (size_t(split) * LT + row_out + rb) * HQ + head;
                ML[at * 2] = m[1];
                ML[at * 2 + 1] = den[1];
            }
        }
    }
}
