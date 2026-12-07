// Inkling 2, a prompt's rows on the NAX tensor unit: causal flash read with on-the-fly relative bias from
// rel_states . rproj, per-row sink logit, optional inline log-scaling (GLOBAL), key-range passes (FIRST/LAST), and
// fused output gate (GATED: 1 = f32 sigmoid GATE [L * HQ * D], 2 = raw T pre-sigmoid GP [1, L, HQ * D] with stride
// GATE_strides[1]).
// q [1, HQ, L, D] and k, v [1, HKV, S, D] (T, any strides over unit last axis); rel [1, L, HQ, DREL] (T, contiguous);
// rproj [R, DREL] (T, contiguous); sinks [1, L, HQ] (ST, strided); GATE ([L * HQ * D] f32 when GATED=1, or strided
// [1, L, HQ * D] T when GATED=2); SO_IN [HQ, L, D] f32 and SML_IN [HQ, L, 2] f32 (used when FIRST=0);
// sizes = { L, S, offset, floor, kb_begin, kb_end }; params = { scale, log_alpha }.
using ext = metal::dextents<int32_t, 2>;
using strides = metal::array<int32_t, 2>;
using dtensor = metal::tensor<device T, ext, metal::tensor_inline>;
using ftensor = metal::tensor<device float, ext, metal::tensor_inline>;
constexpr int BK = 32;
constexpr float LOG2E = 1.4426950408889634f;
const int L = sizes[0];
const int S = sizes[1];
const int offset = sizes[2];
const int log_n_floor = sizes[3];
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int head = threadgroup_position_in_grid.y;
const int kvh = head / (HQ / HKV);
const int row0 = int(threadgroup_position_in_grid.x) * 64 + int(sg) * 16;
if (row0 >= L) return;

// The lane holds columns fn..fn + 3 of each 16-wide piece of the tile, of rows fm and fm + 8.
const short fm = ((lane >> 2) & 4) | ((lane >> 1) & 3);
const short fn = (((lane >> 2) & 2) | (lane & 1)) * 4;
const float sc = params[0] * LOG2E;
const float log_alpha = params[1];

dtensor tQ((device T*)q + head * q_strides[1], ext(D, L), strides{1, int(q_strides[2])});
dtensor tK((device T*)k + kvh * k_strides[1], ext(D, S), strides{1, int(k_strides[2])});
dtensor tV((device T*)v + kvh * v_strides[1], ext(D, S), strides{1, int(v_strides[2])});

constexpr auto dqk = matmul2d_descriptor(16, BK, D, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
constexpr auto dpv = matmul2d_descriptor(16, D, BK, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<dqk, metal::execution_simdgroup> qk;
matmul2d<dpv, metal::execution_simdgroup> pv;

const bool qfull = row0 + 16 <= L;
auto Qc = qk.template get_left_input_cooperative_tensor<T, T, float>();
if (qfull) Qc.load(tQ.template slice<D, 16>(0, row0)); else Qc.load(tQ.slice(0, row0));
using qct_t = metal::remove_addrspace_t<decltype(Qc)>;
using kslice_t = decltype(tK.template slice<D, BK>(0, 0));
using vslice_t = decltype(tV.template slice<D, BK>(0, 0));
using pct_t = decltype(pv.template get_left_input_cooperative_tensor<T, T, float>(
    metal::declval<thread decltype(qk.template get_destination_cooperative_tensor<qct_t, kslice_t, T>())&>()));
auto Oc = pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<pct_t>, vslice_t, float>();

// This lane's two rows: a row past L reads row 0's inputs and is never stored.
const int ra = row0 + fm, rb = row0 + fm + 8;
const bool oka = ra < L, okb = rb < L;
const int dga = S - L + ra, dgb = S - L + rb;
float tau[2] = {1.0f, 1.0f};
if constexpr (GLOBAL) {
    const int ta = offset + 1 + ra;
    const int tb = offset + 1 + rb;
    if (oka && ta > log_n_floor) tau[0] = 1.0f + log_alpha * metal::log(float(ta) / float(log_n_floor));
    if (okb && tb > log_n_floor) tau[1] = 1.0f + log_alpha * metal::log(float(tb) / float(log_n_floor));
}
const float sct[2] = {sc * tau[0], sc * tau[1]};
const float bt[2] = {LOG2E * tau[0], LOG2E * tau[1]};
// Each row's softmax starts from its sink logit: sum 1, output 0, the sink's value being zero.
float m[2] = {
    float(sinks[(oka ? ra : 0) * sinks_strides[1] + head * sinks_strides[2]]) * LOG2E,
    float(sinks[(okb ? rb : 0) * sinks_strides[1] + head * sinks_strides[2]]) * LOG2E,
};
float den[2] = {1.0f, 1.0f};
#if MULTI
if constexpr (!FIRST) {
    ftensor tSOin((device float*)SO_IN + size_t(head) * L * D, ext(D, L), strides{1, D});
    if (qfull) Oc.load(tSOin.template slice<D, 16>(0, row0)); else Oc.load(tSOin.slice(0, row0));
    const size_t sbase = size_t(head) * L * 2;
    m[0] = SML_IN[sbase + size_t(oka ? ra : 0) * 2];
    den[0] = SML_IN[sbase + size_t(oka ? ra : 0) * 2 + 1];
    m[1] = SML_IN[sbase + size_t(okb ? rb : 0) * 2];
    den[1] = SML_IN[sbase + size_t(okb ? rb : 0) * 2 + 1];
} else {
#endif
#pragma clang loop unroll(full)
for (uint16_t i = 0; i < Oc.get_capacity(); i++) Oc[i] = 0;
#if MULTI
}
#endif

const int d0 = S - L + row0;
const int d_last = S - L + metal::min(row0 + 16, L) - 1;
#if MULTI
const int pass_beg = sizes[4];
const int pass_end = metal::min(d_last + 1, sizes[5]);
int k0 = WINDOW > 0 ? metal::max(0, d0 - WINDOW + 1) / BK * BK : 0;
k0 = metal::max(k0, pass_beg);
#else
const int pass_end = d_last + 1;
int k0 = WINDOW > 0 ? metal::max(0, d0 - WINDOW + 1) / BK * BK : 0;
#endif

// 1. Plain loop (global layers past distance R): always full, unmasked, zero relative bias.
if constexpr (WINDOW == 0) {
    const int k_plain_lim = metal::min(d0 - R + 1, pass_end) - BK;
    for (; k0 <= k_plain_lim; k0 += BK) {
        auto Sc = qk.template get_destination_cooperative_tensor<qct_t, kslice_t, float>();
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < Sc.get_capacity(); i++) Sc[i] = 0;
        { auto ks = tK.template slice<D, BK>(0, k0); qk.run(Qc, ks, Sc); }

        float mx_[2] = {m[0], m[1]}, f[2], sum[2] = {0.0f, 0.0f};
#pragma clang loop unroll(full)
        for (int i = 0; i < BK / 2; i++) {
            const int h = (i / 4) % 2;
            const float e = Sc[i] * sct[h];
            Sc[i] = e;
            mx_[h] = metal::max(mx_[h], e);
        }
#pragma clang loop unroll(full)
        for (int r = 0; r < 2; r++) {
            mx_[r] = metal::max(mx_[r], simd_shuffle_xor(mx_[r], 1));
            mx_[r] = metal::max(mx_[r], simd_shuffle_xor(mx_[r], 8));
            f[r] = fast::exp2(m[r] - mx_[r]);
            m[r] = mx_[r];
        }
        auto Ph = qk.template get_destination_cooperative_tensor<qct_t, kslice_t, T>();
#pragma clang loop unroll(full)
        for (int i = 0; i < BK / 2; i++) {
            const float p = fast::exp2(Sc[i] - mx_[(i / 4) % 2]);
            Ph[i] = T(p);
            sum[(i / 4) % 2] += p;
        }
#pragma clang loop unroll(full)
        for (int r = 0; r < 2; r++) {
            sum[r] += simd_shuffle_xor(sum[r], 1);
            sum[r] += simd_shuffle_xor(sum[r], 8);
            den[r] = den[r] * f[r] + sum[r];
        }
#pragma clang loop unroll(full)
        for (int i = 0; i < D / 2; i++) Oc[i] *= f[(i / 4) % 2];
        auto Pc = pv.template get_left_input_cooperative_tensor<T, T, float>(Ph);
        { auto vs = tV.template slice<D, BK>(0, k0); pv.run(Pc, vs, Oc); }
    }
}

// 2. Near/causal loop: tiles within distance R or containing causal/window boundary.
if (k0 < pass_end) {
    const device T* rsa = rel + (size_t(oka ? ra : 0) * HQ + head) * DREL;
    const device T* rsb = rel + (size_t(okb ? rb : 0) * HQ + head) * DREL;
    vec<T, 4> ra4[(DREL + 3) / 4], rb4[(DREL + 3) / 4];
    if constexpr (DREL % 4 == 0) {
        const device vec<T, 4>* sa4 = (const device vec<T, 4>*)rsa;
        const device vec<T, 4>* sb4 = (const device vec<T, 4>*)rsb;
#pragma clang loop unroll(full)
        for (int d = 0; d < DREL / 4; d++) { ra4[d] = sa4[d]; rb4[d] = sb4[d]; }
    }
    for (; k0 < pass_end; k0 += BK) {
        const bool tail = k0 + BK > S;
        auto Sc = qk.template get_destination_cooperative_tensor<qct_t, kslice_t, float>();
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < Sc.get_capacity(); i++) Sc[i] = 0;
        if (!tail) { auto ks = tK.template slice<D, BK>(0, k0); qk.run(Qc, ks, Sc); }
        else { auto ks = tK.slice(0, k0); qk.run(Qc, ks, Sc); }

        float mx_[2] = {m[0], m[1]}, f[2], sum[2] = {0.0f, 0.0f};
#pragma clang loop unroll(full)
        for (int i = 0; i < BK / 2; i++) {
            const int h = (i / 4) % 2;
            const int col = k0 + (i / 8) * 16 + fn + i % 4;
            const int dist = (h ? dgb : dga) - col;
#if MULTI
            const bool ok = (h ? okb : oka) && (LAST || col < pass_end) && dist >= 0 && (WINDOW == 0 || dist < WINDOW);
#else
            const bool ok = (h ? okb : oka) && dist >= 0 && (WINDOW == 0 || dist < WINDOW);
#endif
            float e = -INFINITY;
            if (ok) {
                e = Sc[i] * sct[h];
                if (dist < R) {
                    const device T* rp = rproj + size_t(dist) * DREL;
                    float b = 0.0f;
                    if constexpr (DREL % 4 == 0) {
                        const device vec<T, 4>* rp4 = (const device vec<T, 4>*)rp;
#pragma clang loop unroll(full)
                        for (int d = 0; d < DREL / 4; d++) b += metal::dot(float4(h ? rb4[d] : ra4[d]), float4(rp4[d]));
                    } else {
                        const device T* rv = h ? rsb : rsa;
#pragma clang loop unroll(full)
                        for (int d = 0; d < DREL; d++) b += float(rv[d]) * float(rp[d]);
                    }
                    e += b * bt[h];
                }
            }
            Sc[i] = e;
            mx_[h] = metal::max(mx_[h], e);
        }
#pragma clang loop unroll(full)
        for (int r = 0; r < 2; r++) {
            mx_[r] = metal::max(mx_[r], simd_shuffle_xor(mx_[r], 1));
            mx_[r] = metal::max(mx_[r], simd_shuffle_xor(mx_[r], 8));
            f[r] = fast::exp2(m[r] - mx_[r]);
            m[r] = mx_[r];
        }
        auto Ph = qk.template get_destination_cooperative_tensor<qct_t, kslice_t, T>();
#pragma clang loop unroll(full)
        for (int i = 0; i < BK / 2; i++) {
            const float p = fast::exp2(Sc[i] - mx_[(i / 4) % 2]);
            Ph[i] = T(p);
            sum[(i / 4) % 2] += p;
        }
#pragma clang loop unroll(full)
        for (int r = 0; r < 2; r++) {
            sum[r] += simd_shuffle_xor(sum[r], 1);
            sum[r] += simd_shuffle_xor(sum[r], 8);
            den[r] = den[r] * f[r] + sum[r];
        }
#pragma clang loop unroll(full)
        for (int i = 0; i < D / 2; i++) Oc[i] *= f[(i / 4) % 2];
        auto Pc = pv.template get_left_input_cooperative_tensor<T, T, float>(Ph);
        if (!tail) { auto vs = tV.template slice<D, BK>(0, k0); pv.run(Pc, vs, Oc); }
        else { auto vs = tV.slice(0, k0); pv.run(Pc, vs, Oc); }
    }
}

#if MULTI
if constexpr (!LAST) {
    ftensor tSOout((device float*)SO_OUT + size_t(head) * L * D, ext(D, L), strides{1, D});
    if (qfull) Oc.store(tSOout.template slice<D, 16>(0, row0)); else Oc.store(tSOout.slice(0, row0));
    if (fn == 0) {
        device float* sml = SML_OUT + size_t(head) * L * 2;
        if (oka) { sml[size_t(ra) * 2] = m[0]; sml[size_t(ra) * 2 + 1] = den[0]; }
        if (okb) { sml[size_t(rb) * 2] = m[1]; sml[size_t(rb) * 2 + 1] = den[1]; }
    }
    return;
}
#endif
const float inv[2] = {1.0f / den[0], 1.0f / den[1]};
auto Oh = pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<pct_t>, vslice_t, T>();
if constexpr (GATED == 2) {
    dtensor tG((device T*)GATE + head * D, ext(D, L), strides{1, int(GATE_strides[1])});
    auto Gc = pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<pct_t>, vslice_t, T>();
    if (qfull) Gc.load(tG.template slice<D, 16>(0, row0)); else Gc.load(tG.slice(0, row0));
#pragma clang loop unroll(full)
    for (int i = 0; i < D / 2; i++) {
        const float g = 1.0f / (1.0f + fast::exp(-float(Gc[i])));
        Oh[i] = T(float(T(Oc[i] * inv[(i / 4) % 2])) * g);
    }
} else if constexpr (GATED == 1) {
    using gtensor = metal::tensor<device float, ext, metal::tensor_inline>;
    gtensor tG((device float*)GATE + head * D, ext(D, L), strides{1, HQ * D});
    auto Gc = pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<pct_t>, vslice_t, float>();
    if (qfull) Gc.load(tG.template slice<D, 16>(0, row0)); else Gc.load(tG.slice(0, row0));
#pragma clang loop unroll(full)
    for (int i = 0; i < D / 2; i++) Oh[i] = T(float(T(Oc[i] * inv[(i / 4) % 2])) * Gc[i]);
} else {
#pragma clang loop unroll(full)
    for (int i = 0; i < D / 2; i++) Oh[i] = T(Oc[i] * inv[(i / 4) % 2]);
}
dtensor tO((device T*)out + head * D, ext(D, L), strides{1, HQ * D});
if (qfull) { auto os = tO.template slice<D, 16>(0, row0); Oh.store(os); } else { auto os = tO.slice(0, row0); Oh.store(os); }
