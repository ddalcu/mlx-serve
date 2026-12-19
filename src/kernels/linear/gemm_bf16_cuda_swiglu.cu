  // Eight gate rows alternate with eight up rows, so each MMA lane owns both inputs.
  int M = 1;
  for (int i = 0; i < x_ndim - 1; i++) M *= x_shape[i];
  int lda;
  if (!bf16g::rows_ok(x, x_shape, x_strides, x_ndim, w, w_strides, lda)) {
    bf16g::fill_nan(y, (long long)M * (N_ / 2));
    return;
  }
  int ldw = (int)w_strides[0];
  extern __shared__ __align__(128) unsigned char g_smem[];
  bf16g::gemm_tn<BM_, BN_, WARPS_M_, WARPS_N_, STAGES_, GROUP_N_, 1, RASTER_>(
      x, w, y, M, N_, K_, lda, ldw, N_ / 2, blockIdx.x, g_smem, silu);
