constexpr int KN = 32, KSTR = 128, R_PER_SG = 3, RB = 8 * R_PER_SG;
const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
const ushort lane = thread_index_in_simdgroup;
const int L = q_shape[0], nb = keys_shape[0];
const int l0 = int(threadgroup_position_in_grid.y) * RB;
const int l_max = metal::min(l0 + RB - 1, L - 1);
const int it_n = meta[2];
const int tile0 = int(threadgroup_position_in_grid.x) * (it_n * KN);
const int max_seen = (meta[0] + l_max + 1) / meta[1];
if (tile0 >= max_seen) {
  const int end = metal::min(nb, tile0 + it_n * KN);
  for (int rr = l0; rr <= l_max; ++rr)
    for (int n = tile0 + int(tid); n < end; n += 256) scores[size_t(rr) * nb + n] = -INFINITY;
  return;
}

const ushort qid = lane >> 2;
const short fm = short((qid & 4u) | ((lane >> 1) & 3u));
const short fn = short(((qid & 2u) | (lane & 1u)) * 4u);
const float sc = wsc[0];
int lr[R_PER_SG], seen[R_PER_SG];
float w0[R_PER_SG], w1[R_PER_SG], w2[R_PER_SG], w3[R_PER_SG];
#pragma clang loop unroll(full)
for (int rr = 0; rr < R_PER_SG; ++rr) {
  lr[rr] = l0 + int(sg) + rr * 8;
  if (lr[rr] < L) {
    seen[rr] = (meta[0] + lr[rr] + 1) / meta[1];
    const size_t wb = size_t(lr[rr]) * 32;
    w0[rr] = float(w[wb + fm]) * sc;
    w1[rr] = float(w[wb + fm + 8]) * sc;
    w2[rr] = float(w[wb + fm + 16]) * sc;
    w3[rr] = float(w[wb + fm + 24]) * sc;
  } else {
    seen[rr] = 0;
    w0[rr] = 0.0f;
    w1[rr] = 0.0f;
    w2[rr] = 0.0f;
    w3[rr] = 0.0f;
  }
}

using ext_t = metal::dextents<int, 2>;
using str_t = metal::array<int, 2>;
constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
    32, 32, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;

alignas(16) threadgroup bfloat kt[2][KN * KSTR];
const int k_local = int(tid) >> 3;
const int c_sub = int(tid) & 7;
auto load_raw = [&](int n0, thread uint4& v0, thread uint4& v1) {
  const int kn = n0 + k_local;
  if (kn < nb) {
    const device uint4* kp = (const device uint4*)(keys + size_t(kn) * KSTR + c_sub * 16);
    v0 = kp[0];
    v1 = kp[1];
  } else {
    v0 = uint4(0u);
    v1 = uint4(0u);
  }
};
auto store_kt = [&](int buf, uint4 v0, uint4 v1) {
  threadgroup uint4* dst = (threadgroup uint4*)(kt[buf] + k_local * KSTR + c_sub * 16);
  dst[0] = v0;
  dst[1] = v1;
};

uint4 nv0 = uint4(0u), nv1 = uint4(0u);
if (tile0 < nb) {
  load_raw(tile0, nv0, nv1);
  store_kt(0, nv0, nv1);
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);

for (int it = 0; it < it_n; ++it) {
  const int n0 = tile0 + it * KN;
  if (n0 >= nb) break;
  if (n0 >= max_seen) {
    const int end = metal::min(nb, tile0 + it_n * KN);
    for (int rr = l0; rr <= l_max; ++rr)
      for (int n = n0 + int(tid); n < end; n += 256) scores[size_t(rr) * nb + n] = -INFINITY;
    break;
  }
  const int buf = it & 1;
  const bool has_next = (it + 1 < it_n) && (n0 + KN < nb) && (n0 + KN < max_seen);
  if (has_next) load_raw(n0 + KN, nv0, nv1);
  tensor<threadgroup bfloat, ext_t, metal::tensor_inline> kt_t(kt[buf], ext_t(128, 32), str_t{1, KSTR});
  auto k0 = kt_t.template slice<128, 32>(0, 0);
  #pragma clang loop unroll(full)
  for (int rr = 0; rr < R_PER_SG; ++rr) {
    const int l = lr[rr];
    if (l < L) {
      if (n0 >= seen[rr]) {
        const int n = n0 + int(lane);
        if (n < nb) scores[size_t(l) * nb + n] = -INFINITY;
      } else {
        tensor<device bfloat, ext_t, metal::tensor_inline> qt_t(
            (device bfloat*)(q + size_t(l) * 32 * 128), ext_t(128, 32), str_t{1, 128});
        auto q0 = qt_t.template slice<128, 32>(0, 0);
        auto c = qk_op.template get_destination_cooperative_tensor<decltype(q0), decltype(k0), float>();
        qk_op.run(q0, k0, c);
        #pragma clang loop unroll(full)
        for (int u = 0; u < 2; ++u) {
          float4 sv;
          #pragma clang loop unroll(full)
          for (int j = 0; j < 4; ++j) {
            const float d0 = c[u * 8 + j];
            const float d1 = c[u * 8 + 4 + j];
            const float d2 = c[16 + u * 8 + j];
            const float d3 = c[16 + u * 8 + 4 + j];
            float acc = ((d0 < 0.0f) ? 0.0f : d0) * w0[rr]
                      + ((d1 < 0.0f) ? 0.0f : d1) * w1[rr]
                      + ((d2 < 0.0f) ? 0.0f : d2) * w2[rr]
                      + ((d3 < 0.0f) ? 0.0f : d3) * w3[rr];
            acc += metal::simd_shuffle_xor(acc, ushort(2));
            acc += metal::simd_shuffle_xor(acc, ushort(4));
            acc += metal::simd_shuffle_xor(acc, ushort(16));
            sv[j] = acc;
          }
          if (fm == 0) {
            const int base_n = n0 + u * 16 + int(fn);
            const size_t out_off = size_t(l) * nb + base_n;
            if (base_n + 4 <= seen[rr] && base_n + 4 <= nb && (out_off & 3u) == 0u) {
              *(device float4*)(scores + out_off) = sv;
            } else {
              #pragma clang loop unroll(full)
              for (int j = 0; j < 4; ++j) {
                const int n = base_n + j;
                if (n < nb) scores[size_t(l) * nb + n] = n < seen[rr] ? sv[j] : -INFINITY;
              }
            }
          }
        }
      }
    }
  }
  if (has_next) store_kt(buf ^ 1, nv0, nv1);
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
}
