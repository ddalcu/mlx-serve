  // Eight gate rows alternate with eight up rows, so each MMA lane owns both inputs.
  extern __shared__ __align__(128) unsigned char g_smem[];
  bf16g::gemm_tn<BM_, BN_, WARPS_M_, WARPS_N_, STAGES_, GROUP_N_, RASTER_>(
      x, w, y, x_shape[0], N_, K_, x_strides[0], x_strides[1], N_ / 2, blockIdx.x, g_smem, sigtab);
