// Adapted from Sushi, MIT. Copyright (c) 2026 Theinruj Toranavikrai and David Dalcu.
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

// Each lane stages 32 packed weights. The signed codes use a midpoint offset,
// restored with the affine bias using the activation sum for this group.
template <typename T>
struct AffineInt8Loader {
  const int bits;
  const int half_bytes;
  const int group_bytes;
  const short n_words;
  const int offset;

  short bi;
  short bj;
  const device uint8_t* src;
  const device T* s_base;
  const device T* b_base;
  uint32_t raw[6];
  T scale;
  T bias;

  AffineInt8Loader(
      const device uint32_t* w,
      const device T* scales,
      const device T* biases,
      int K,
      int y_col,
      uint simd_gid,
      uint simd_lid,
      int bits_) thread
      : bits(bits_),
        half_bytes((32 * bits_) >> 3),
        group_bytes((64 * bits_) >> 3),
        n_words(short(((32 * bits_) >> 3) / 4)),
        offset(1 << (bits_ - 1)) {
    const short tidx = short(simd_gid) * 32 + short(simd_lid);
    bi = tidx >> 1;
    bj = tidx & 1;
    const int nrow = y_col + bi;
    const int K_bytes = (K * bits) >> 3;
    const int KG_w = K >> 6;
    src = (const device uint8_t*)w + int64_t(nrow) * K_bytes + bj * half_bytes;
    s_base = scales + int64_t(nrow) * KG_w;
    b_base = biases + int64_t(nrow) * KG_w;
  }

  void fetch(int g) thread {
    const device uint32_t* p = (const device uint32_t*)(src + int64_t(g) * group_bytes);
    #pragma clang loop unroll(full)
    for (short i = 0; i < 6; i++) raw[i] = (i < n_words) ? p[i] : 0u;
    if (bj == 0) {
      scale = s_base[g];
      bias = b_base[g];
    }
  }

  void store_w(threadgroup int8_t* dst) const thread {
    dst += bi * 80 + bj * 32;
    uint32_t q[8];
    if (bits == 4) {
      #pragma clang loop unroll(full)
      for (short i = 0; i < 4; i++) {
        const uint32_t u = raw[i];
        const uint32_t v0 = (u & 0x000F000Fu) | ((u & 0x00F000F0u) << 4);
        const uint32_t v1 = ((u >> 8) & 0x000F000Fu) | ((u & 0xF000F000u) >> 4);
        const uint32_t lo = (v0 & 0x0000FFFFu) | (v1 << 16);
        const uint32_t hi = (v0 >> 16) | (v1 & 0xFFFF0000u);
        q[2 * i] = (lo + 0x78787878u) ^ 0x80808080u;
        q[2 * i + 1] = (hi + 0x78787878u) ^ 0x80808080u;
      }
    } else if (bits == 5) {
      const uint32_t w0 = raw[0];
      const uint32_t w1 = raw[1];
      const uint32_t w2 = raw[2];
      const uint32_t w3 = raw[3];
      const uint32_t w4 = raw[4];
      const uint32_t seg[8] = {
          w0 & 0xfffffu,
          (w0 >> 20) | ((w1 & 0xffu) << 12),
          (w1 >> 8) & 0xfffffu,
          (w1 >> 28) | ((w2 & 0xffffu) << 4),
          (w2 >> 16) | ((w3 & 0xfu) << 16),
          (w3 >> 4) & 0xfffffu,
          (w3 >> 24) | ((w4 & 0xfffu) << 8),
          w4 >> 12};
      #pragma clang loop unroll(full)
      for (short j = 0; j < 8; j++) {
        const uint32_t v = seg[j];
        const uint32_t b = (v & 0x1fu) | ((v << 3) & 0x1f00u) | ((v << 6) & 0x1f0000u) | ((v << 9) & 0x1f000000u);
        q[j] = (b + 0x70707070u) ^ 0x80808080u;
      }
    } else {
      #pragma clang loop unroll(full)
      for (short i = 0; i < 2; i++) {
        const uint32_t w0 = raw[3 * i];
        const uint32_t w1 = raw[3 * i + 1];
        const uint32_t w2 = raw[3 * i + 2];
        const uint32_t seg[4] = {
            w0 & 0xffffffu,
            (w0 >> 24) | ((w1 & 0xffffu) << 8),
            (w1 >> 16) | ((w2 & 0xffu) << 16),
            w2 >> 8};
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; j++) {
          const uint32_t v = seg[j];
          const uint32_t b = (v & 0x3fu) | ((v << 2) & 0x3f00u) | ((v << 4) & 0x3f0000u) | ((v << 6) & 0x3f000000u);
          q[4 * i + j] = (b + 0x60606060u) ^ 0x80808080u;
        }
      }
    }
    *(threadgroup uint4*)dst = uint4(q[0], q[2], q[4], q[6]);
    *(threadgroup uint4*)(dst + 16) = uint4(q[1], q[3], q[5], q[7]);
  }

  void store(threadgroup int8_t* dst, threadgroup T* sb, threadgroup T* fb) const thread {
    store_w(dst);
    if (bj == 0) {
      const short slot = (bi % 16) / 4 * 16 + bi / 16 * 4 + bi % 4;
      sb[slot] = scale;
      fb[slot] = bias;
    }
  }
};

template <typename CTA>
inline void affine_int8_unpack_a(thread CTA& ct_a, const thread uint2 (&a_cur)[2]) {
  #pragma clang loop unroll(full)
  for (short r = 0; r < 2; r++) {
    const char4 lo = as_type<char4>(a_cur[r].x);
    const char4 hi = as_type<char4>(a_cur[r].y);
    #pragma clang loop unroll(full)
    for (short c = 0; c < 4; c++) {
      ct_a[4 * r + c] = lo[c];
      ct_a[8 + 4 * r + c] = hi[c];
    }
  }
}

template <typename T, typename CT>
inline void affine_int8_accum_step(
    thread float4* d0,
    thread float4* d1,
    const thread CT& ct_c,
    const threadgroup T* sb_fn,
    const threadgroup T* fb_fn,
    float xg0,
    float xg1,
    float xs0,
    float xs1,
    int offset) {
  const threadgroup vec<T, 4>* sv = (const threadgroup vec<T, 4>*)sb_fn;
  const threadgroup vec<T, 4>* fv = (const threadgroup vec<T, 4>*)fb_fn;
  const float off_f = float(offset);
  const bool tiny0 = (xg0 < 0.0f);
  const bool tiny1 = (xg1 < 0.0f);
  const float m0 = tiny0 ? 0x1.0p-64f : 1.0f;
  const float m1 = tiny1 ? 0x1.0p-64f : 1.0f;
  const float g0 = tiny0 ? -xg0 : xg0;
  const float g1 = tiny1 ? -xg1 : xg1;
  #pragma clang loop unroll(full)
  for (short n = 0; n < 4; n++) {
    const float4 s4 = float4(sv[n]);
    const float4 b4 = float4(fv[n]);
    const float4 f4 = fma(float4(off_f), s4, b4);
    const float4 c0 = float4(ct_c[8 * n + 0], ct_c[8 * n + 1], ct_c[8 * n + 2], ct_c[8 * n + 3]);
    const float4 c1 = float4(ct_c[8 * n + 4], ct_c[8 * n + 5], ct_c[8 * n + 6], ct_c[8 * n + 7]);
    const float4 coeff0 = fma(c0, s4, xs0 * f4);
    const float4 coeff1 = fma(c1, s4, xs1 * f4);
    d0[n] = fma(coeff0 * m0, g0, d0[n]);
    d1[n] = fma(coeff1 * m1, g1, d1[n]);
  }
}

template <typename T>
inline void affine_int8_nax_gemm_tile(
    const device int8_t* xq,
    const device float* xs,
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    device T* y_out,
    int K,
    int N,
    int y_row,
    int y_col,
    int rows,
    uint simd_gid,
    uint simd_lid,
    threadgroup int8_t* Ws,
    threadgroup T* Sb,
    threadgroup T* Fb,
    int bits) {
  constexpr int BK = 64;
  constexpr int BN = 64;
  constexpr int SM = 16;
  constexpr int BK_padded = 80;
  constexpr int tile_size = BN * BK_padded;
  const int KG = K >> 6;
  const int sm = SM * int(simd_gid);
  using loader_t = AffineInt8Loader<T>;
  loader_t loader_w(w, scales, biases, K, y_col, simd_gid, simd_lid, bits);

  const short qid = short(simd_lid) >> 2;
  const short fm = (qid & 4) | ((short(simd_lid) >> 1) & 3);
  const short fn = ((qid & 2) | (short(simd_lid) & 1)) * 4;
  const device uint2* x0 = (const device uint2*)(xq + int64_t(y_row + sm + fm) * K + 2 * fn);
  const device uint2* x1 = x0 + K;
  const device float* xs_row = xs + int64_t(y_row + sm + fm) * 2 * int64_t(KG);

  constexpr auto desc_mul = mpp::tensor_ops::matmul2d_descriptor(
      16, BN, 32, false, true, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  constexpr auto desc_acc = mpp::tensor_ops::matmul2d_descriptor(
      16, BN, 32, false, true, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc_mul, metal::execution_simdgroup> gemm_op_mul;
  mpp::tensor_ops::matmul2d<desc_acc, metal::execution_simdgroup> gemm_op_acc;
  using b_extents = metal::extents<int, 32, BN>;
  using b_tensor = metal::tensor<threadgroup int8_t, b_extents, metal::tensor_inline>;
  auto ct_a = gemm_op_mul.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
  auto ct_c = gemm_op_mul.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>, b_tensor, int>();
  #pragma clang loop unroll(full)
  for (short i = 0; i < 32; i++) {
    ct_c[i] = 0;
  }
  float4 d0[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
  float4 d1[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
  uint2 a_cur[2] = {uint2(0), uint2(0)};

  loader_w.fetch(0);
  loader_w.store(Ws, Sb, Fb);
  if (rows > 0) {
    a_cur[0] = x0[0];
    a_cur[1] = x1[0];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int k = 0, it = 0; k < K; k += BK, it++) {
    const bool more = (k + BK) < K;
    if (more) {
      const int g_next = (k + BK) >> 6;
      loader_w.fetch(g_next);
    }
    if (rows > 0) {
      threadgroup int8_t* ws = Ws + (it & 1) * tile_size;
      const threadgroup T* sb = Sb + (it & 1) * BN;
      const threadgroup T* fb = Fb + (it & 1) * BN;
      const int g = k >> 6;
      const float xg0 = xs_row[g];
      const float xg1 = xs_row[16 * KG + g];
      const float xs0 = xs_row[KG + g];
      const float xs1 = xs_row[16 * KG + KG + g];
      {
        const uint2 a_next[2] = {x0[(k + 32) >> 3], x1[(k + 32) >> 3]};
        affine_int8_unpack_a(ct_a, a_cur);
        b_tensor tB(ws, b_extents(), metal::array<int, 2>{1, BK_padded});
        gemm_op_mul.run(ct_a, tB, ct_c);
        a_cur[0] = a_next[0];
        a_cur[1] = a_next[1];
      }
      {
        uint2 a_next[2] = {a_cur[0], a_cur[1]};
        if (more) {
          a_next[0] = x0[(k + BK) >> 3];
          a_next[1] = x1[(k + BK) >> 3];
        }
        affine_int8_unpack_a(ct_a, a_cur);
        b_tensor tB(ws + 32, b_extents(), metal::array<int, 2>{1, BK_padded});
        gemm_op_acc.run(ct_a, tB, ct_c);
        a_cur[0] = a_next[0];
        a_cur[1] = a_next[1];
      }
      affine_int8_accum_step<T>(
          d0, d1, ct_c, sb + 4 * fn, fb + 4 * fn, xg0, xg1, xs0, xs1, loader_w.offset);
    }
    if (more) {
      const int next_buf = (it + 1) & 1;
      loader_w.store(Ws + next_buf * tile_size, Sb + next_buf * BN, Fb + next_buf * BN);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  if (rows <= 0) {
    return;
  }
  device T* y = y_out + int64_t(y_row + sm) * N + y_col;
  #pragma clang loop unroll(full)
  for (short n = 0; n < 4; n++) {
    const int c0 = 16 * n + fn;
    if (fm < rows) *(device vec<T, 4>*)(y + int64_t(fm) * N + c0) = vec<T, 4>(d0[n]);
    if (fm + 8 < rows) *(device vec<T, 4>*)(y + int64_t(fm + 8) * N + c0) = vec<T, 4>(d1[n]);
  }
}
