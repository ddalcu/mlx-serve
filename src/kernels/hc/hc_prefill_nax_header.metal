// SPDX-License-Identifier: Apache-2.0
// Ported from oMLX (jundot/omlx) omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/hc_prefill_nax.py
// @ 94363f89. Copyright © 2023-2025 Apple Inc. (MIT): the fragment/mma helpers and the dequantization are MLX's
// steel/gemm/nax.h and quantized_nax.h, so the tile loop issues MLX's qmm_t_nax matmuls in its K order.
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

template <int bits>
inline constexpr short hcn_pack_factor() {
  return (bits == 3 || bits == 5) ? 8 : (bits == 6 ? 4 : 8 / bits);
}

template <int bits>
inline constexpr short hcn_bytes_per_pack() {
  constexpr int power_of_2_bits = (bits & (bits - 1)) == 0;
  return power_of_2_bits ? 1 : (bits == 5 ? 5 : 3);
}

// QuantizedBlockLoader<T, 64, 64, BKP, 1, 128, 64, bits>: thread t dequantizes NR packs of weight-tile row t / 2.
template <int bits>
struct HcnLoader {
  static constant constexpr short PF = hcn_pack_factor<bits>();
  static constant constexpr short BPP = hcn_bytes_per_pack<bits>();
  static constant constexpr short BCP = 64 / PF;
  static constant constexpr short NR = BCP * 64 / 128;
  static_assert(NR * BPP % 4 == 0, "whole 32-bit words per loader thread");
};

inline uint hcn_byte(thread const uint32_t* wv, int k) {
  return (wv[k >> 2] >> ((k & 3) * 8)) & 0xffu;
}

// MLX's dequantize() on the same integer: scale * q is exact in fp32, so the add rounds once as MLX's does.
template <typename T, int bits>
inline void hcn_load_w(const device uint8_t* src, T scale, T bias, threadgroup T* dst) {
  using L = HcnLoader<bits>;
  constexpr int NW = L::NR * L::BPP / 4;
  const float s = float(scale);
  const float b = float(bias);
  uint32_t wv[NW];
  _Pragma("clang loop unroll(full)")
  for (int i = 0; i < NW; i++) wv[i] = ((const device uint32_t*)src)[i];
  if (bits == 4) {
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < NW; i++) {
      vec<T, 8> v;
      _Pragma("clang loop unroll(full)")
      for (int j = 0; j < 8; j++) v[j] = static_cast<T>(s * float((wv[i] >> (4 * j)) & 0xfu) + b);
      *(threadgroup vec<T, 8>*)(dst + 8 * i) = v;
    }
  } else if (bits == 8) {
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < NW; i++) {
      vec<T, 4> v;
      _Pragma("clang loop unroll(full)")
      for (int j = 0; j < 4; j++) v[j] = static_cast<T>(s * float((wv[i] >> (8 * j)) & 0xffu) + b);
      *(threadgroup vec<T, 4>*)(dst + 4 * i) = v;
    }
  } else if (bits == 5) {
    _Pragma("clang loop unroll(full)")
    for (int p = 0; p < L::NR; p++) {
      const uint w0 = hcn_byte(wv, 5 * p);
      const uint w1 = hcn_byte(wv, 5 * p + 1);
      const uint w2 = hcn_byte(wv, 5 * p + 2);
      const uint w3 = hcn_byte(wv, 5 * p + 3);
      const uint w4 = hcn_byte(wv, 5 * p + 4);
      vec<T, 8> v;
      v[0] = static_cast<T>(float(w0 & 0x1f) * s + b);
      v[1] = static_cast<T>(float(((w0 & 0xe0) >> 5) + ((w1 & 0x3) << 3)) * s + b);
      v[2] = static_cast<T>(float((w1 & 0x7c) >> 2) * s + b);
      v[3] = static_cast<T>(float(((w1 & 0x80) >> 7) + ((w2 & 0xf) << 1)) * s + b);
      v[4] = static_cast<T>(float(((w2 & 0xf0) >> 4) + ((w3 & 0x1) << 4)) * s + b);
      v[5] = static_cast<T>(float((w3 & 0x3e) >> 1) * s + b);
      v[6] = static_cast<T>(float(((w3 & 0xc0) >> 6) + ((w4 & 0x7) << 2)) * s + b);
      v[7] = static_cast<T>(float((w4 & 0xf8) >> 3) * s + b);
      *(threadgroup vec<T, 8>*)(dst + 8 * p) = v;
    }
  } else if (bits == 6) {
    _Pragma("clang loop unroll(full)")
    for (int p = 0; p < L::NR; p++) {
      const uint w0 = hcn_byte(wv, 3 * p);
      const uint w1 = hcn_byte(wv, 3 * p + 1);
      const uint w2 = hcn_byte(wv, 3 * p + 2);
      vec<T, 4> v;
      v[0] = static_cast<T>(float(w0 & 0x3f) * s + b);
      v[1] = static_cast<T>(float(((w0 >> 6) & 0x03) + ((w1 & 0x0f) << 2)) * s + b);
      v[2] = static_cast<T>(float(((w1 >> 4) & 0x0f) + ((w2 & 0x03) << 4)) * s + b);
      v[3] = static_cast<T>(float((w2 >> 2) & 0x3f) * s + b);
      *(threadgroup vec<T, 4>*)(dst + 4 * p) = v;
    }
  }
}

inline short2 hcn_frag_coord(ushort lane) {
  const short qid = short(lane >> 2);
  const short fm = (qid & 4) | ((short(lane) >> 1) & 3);
  const short fn = ((qid & 2) | (short(lane) & 1)) * 4;
  return short2(fn, fm);
}

typedef vec<float, 8> hcn_acc;

// BaseNAXFrag::mma: C[0..1] += A * B[0..1]^T over one 16-deep K slice.
template <typename T>
inline void hcn_mma(thread hcn_acc& c0, thread hcn_acc& c1, thread const vec<T, 8>& a, thread const vec<T, 8>& b0,
                    thread const vec<T, 8>& b1) {
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 16, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> gemm_op;
  auto ct_a = gemm_op.template get_left_input_cooperative_tensor<T, T, float>();
  auto ct_b = gemm_op.template get_right_input_cooperative_tensor<T, T, float>();
  auto ct_c = gemm_op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>,
                                                                  metal::remove_addrspace_t<decltype(ct_b)>, float>();
  _Pragma("clang loop unroll(full)")
  for (short i = 0; i < 8; i++) ct_a[i] = a[i];
  _Pragma("clang loop unroll(full)")
  for (short i = 0; i < 8; i++) {
    ct_b[i] = b0[i];
    ct_b[8 + i] = b1[i];
  }
  _Pragma("clang loop unroll(full)")
  for (short i = 0; i < 8; i++) {
    ct_c[i] = c0[i];
    ct_c[8 + i] = c1[i];
  }
  gemm_op.run(ct_a, ct_b, ct_c);
  _Pragma("clang loop unroll(full)")
  for (short i = 0; i < 8; i++) {
    c0[i] = ct_c[i];
    c1[i] = ct_c[8 + i];
  }
}

// A fragment (rows fm, fm + 8; columns fn .. fn + 3) of a row-major device matrix; unless FULL, rows at or past
// `rows` read as zero (load_safe).
template <typename T, bool FULL>
inline vec<T, 8> hcn_load_a(const device T* src, int ld, short2 fc, int rows) {
  vec<T, 8> v;
  _Pragma("clang loop unroll(full)")
  for (short r = 0; r < 2; r++) {
    const int row = fc.y + r * 8;
    vec<T, 4> q = vec<T, 4>(0);
    if (FULL || row < rows) q = *(const device vec<T, 4>*)(src + row * ld + fc.x);
    v[4 * r] = q[0];
    v[4 * r + 1] = q[1];
    v[4 * r + 2] = q[2];
    v[4 * r + 3] = q[3];
  }
  return v;
}

template <typename T, int LD>
inline vec<T, 8> hcn_load_b(const threadgroup T* src, short2 fc) {
  vec<T, 8> v;
  _Pragma("clang loop unroll(full)")
  for (short r = 0; r < 2; r++) {
    const vec<T, 4> q = *(const threadgroup vec<T, 4>*)(src + (fc.y + r * 8) * LD + fc.x);
    v[4 * r] = q[0];
    v[4 * r + 1] = q[1];
    v[4 * r + 2] = q[2];
    v[4 * r + 3] = q[3];
  }
  return v;
}

// qmm_t_nax_tgp_impl's K loop for one 32x32 simdgroup tile: per 64-deep K step the weight tile is dequantized
// between two barriers, then kk1 = 0, 32 each run tile_matmad_nax's (mm, kk) sequence of 16x32x16 matmuls.
template <typename T, int bits, int BKP, bool FULL>
inline void hcn_gemm(thread hcn_acc (&C)[2][2], const device T* xa, int K, const threadgroup T* wt,
                     const device uint8_t* wsrc, const device T* ssrc, const device T* bsrc, threadgroup T* wdst,
                     short2 fc, int rows) {
  using L = HcnLoader<bits>;
  for (int k = 0; k < K; k += 64) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    hcn_load_w<T, bits>(wsrc + k * L::BPP / L::PF, ssrc[k / 64], bsrc[k / 64], wdst);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    _Pragma("clang loop unroll(disable)")
    for (short kk1 = 0; kk1 < 64; kk1 += 32) {
      vec<T, 8> A[2][2];
      vec<T, 8> B[2][2];
      volatile int compiler_barrier;
      _Pragma("clang loop unroll(full)")
      for (short i = 0; i < 2; i++) {
        _Pragma("clang loop unroll(full)")
        for (short j = 0; j < 2; j++) A[i][j] = hcn_load_a<T, FULL>(xa + (i * 16) * K + k + kk1 + j * 16, K, fc, rows - i * 16);
      }
      _Pragma("clang loop unroll(full)")
      for (short i = 0; i < 2; i++) {
        _Pragma("clang loop unroll(full)")
        for (short j = 0; j < 2; j++) B[i][j] = hcn_load_b<T, BKP>(wt + (i * 16) * BKP + kk1 + j * 16, fc);
      }
      _Pragma("clang loop unroll(full)")
      for (short mm = 0; mm < 2; mm++) {
        _Pragma("clang loop unroll(full)")
        for (short kk = 0; kk < 2; kk++) hcn_mma<T>(C[mm][0], C[mm][1], A[mm][kk], B[0][kk], B[1][kk]);
      }
      (void)compiler_barrier;
    }
  }
}
