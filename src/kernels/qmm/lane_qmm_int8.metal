  // MLX's `affine_qmm_t_int_nax` (quantized_nax.h, MIT) over a tiled weight:
  // XQ/XS from `lane_qmm_int8_quant` (rows padded to BM), 16 x 64 x 32 int8
  // MMAs with x in registers and the weights in threadgroup memory. Where a
  // group ends, y += sx * s * C + sum(x) * (b + 2^(BITS-1) * s) in fp32 (MLX
  // adds the second term with one MMA at the end, from strides the tiled
  // (s, b) pairs do not have).
  const uint simd_gid = simdgroup_index_in_threadgroup;
  const uint simd_lid = thread_index_in_simdgroup;
  const int M = mdims[0];
  constexpr int BK = 64, BN = 64, SM = 16, KG = K / 64, TK = BK / 32;
  constexpr int BK_padded = BK + 16;
  constexpr int tile_size = BN * BK_padded;
  using loader_t = LaneInt8Loader<BITS, NT, KG, NTOT>;
  threadgroup int8_t Ws[2 * tile_size];
  threadgroup bfloat Sb[2 * BN] __attribute__((aligned(16)));
  threadgroup bfloat Fb[2 * BN] __attribute__((aligned(16)));
  const int y_row = threadgroup_position_in_grid.y * BM;
  const int y_col = threadgroup_position_in_grid.x * BN;
  loader_t loader_w(W, ST, BT, R0 + y_col, simd_gid, simd_lid);

  const int sm = SM * int(simd_gid);
  const int rows = min(SM, M - y_row - sm);
  const short2 sc = BaseNAXFrag::get_coord();
  const short fm = sc.y;
  const short fn = sc.x;
  const device uint2* x0 = (const device uint2*)(XQ + (y_row + sm + fm) * int64_t(K) + 2 * fn);
  const device uint2* x1 = x0 + K;
  const device float* xs = XS + (y_row + sm + fm) * 2 * int64_t(KG);

  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, BN, 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> gemm_op;
  using b_extents = extents<int, 32, BN>;
  using b_tensor = tensor<threadgroup int8_t, b_extents, tensor_inline>;
  auto ct_a = gemm_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
  auto ct_c = gemm_op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>, b_tensor, int>();
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < 32; i++) {
    ct_c[i] = 0;
  }
  NAXTile<float, 1, BN / 16> Dtile;
  Dtile.clear();
  uint2 a_cur[2];

  loader_w.fetch(0);
  loader_w.store(Ws, Sb, Fb);
  if (rows > 0) {
    a_cur[0] = x0[0];
    a_cur[1] = x1[0];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int k = 0, it = 0; k < K; k += BK, it++) {
    const bool more = k + BK < K;
    if (more) {
      loader_w.fetch(k + BK);
    }
    if (rows > 0) {
      threadgroup int8_t* ws = Ws + (it & 1) * tile_size;
      const threadgroup bfloat* sb = Sb + (it & 1) * BN;
      const threadgroup bfloat* fb = Fb + (it & 1) * BN;
      const int g = k / 64;
      // x scale and sum of rows fm and fm + 8 for this group
      const float xg[2] = {xs[g], xs[16 * KG + g]};
      const float xsum[2] = {xs[KG + g], xs[16 * KG + KG + g]};
      STEEL_PRAGMA_UNROLL
      for (short s = 0; s < TK; s++) {
        const int kn = s + 1 < TK ? k + 32 * (s + 1) : (more ? k + BK : k);
        const uint2 a_next[2] = {x0[kn / 8], x1[kn / 8]};
        STEEL_PRAGMA_UNROLL
        for (short r = 0; r < 2; r++) {
          const char4 lo = as_type<char4>(a_cur[r].x);
          const char4 hi = as_type<char4>(a_cur[r].y);
          STEEL_PRAGMA_UNROLL
          for (short c = 0; c < 4; c++) {
            ct_a[4 * r + c] = lo[c];
            ct_a[8 + 4 * r + c] = hi[c];
          }
        }
        b_tensor tB(ws + 32 * s, b_extents(), array<int, 2>{1, BK_padded});
        gemm_op.run(ct_a, tB, ct_c);
        a_cur[0] = a_next[0];
        a_cur[1] = a_next[1];
      }
      // The group ends with this step: scales and biases of columns 16 * n + fn .. + 3
      const threadgroup vec<bfloat, 8>* sv = (const threadgroup vec<bfloat, 8>*)(sb + 4 * fn);
      const threadgroup vec<bfloat, 8>* fv = (const threadgroup vec<bfloat, 8>*)(fb + 4 * fn);
      const vec<bfloat, 8> sw[2] = {sv[0], sv[1]};
      const vec<bfloat, 8> bw[2] = {fv[0], fv[1]};
      STEEL_PRAGMA_UNROLL
      for (short n = 0; n < BN / 16; n++) {
        STEEL_PRAGMA_UNROLL
        for (short e = 0; e < 8; e++) {
          const float s = float(sw[n / 2][4 * (n % 2) + e % 4]);
          const float f = fma(float(loader_t::offset), s, float(bw[n / 2][4 * (n % 2) + e % 4]));
          float acc = Dtile.frag_at(0, n)[e];
          acc = fma(float(ct_c[8 * n + e]), xg[e / 4] * s, acc);
          Dtile.frag_at(0, n)[e] = fma(xsum[e / 4], f, acc);
        }
      }
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < 32; i++) {
        ct_c[i] = 0;
      }
    }
    if (more) {
      loader_w.store(Ws + ((it + 1) & 1) * tile_size, Sb + ((it + 1) & 1) * BN, Fb + ((it + 1) & 1) * BN);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (rows <= 0) {
    return;
  }
  device bfloat* y = Y + (y_row + sm) * int64_t(N) + y_col;
  if (rows == SM) {
    Dtile.store(y, N);
  } else {
    Dtile.store_safe(y, N, short2(BN, rows));
  }
