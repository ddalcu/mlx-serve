  // One 128-column head per tile. The RoPE table starts at position zero for every sequence.
  int M = 1;
  for (int i = 0; i < x_ndim - 1; i++) M *= x_shape[i];
  int lda;
  const bool norms_ok = qw_strides[0] == 1 && kw_strides[0] == 1 &&
                        ((reinterpret_cast<size_t>(qw) | reinterpret_cast<size_t>(kw)) & 15) == 0;
  if (!norms_ok || !bf16g::rows_ok(x, x_shape, x_strides, x_ndim, w, w_strides, lda)) {
    bf16g::fill_nan(q, (long long)M * HQ_ * 128);
    bf16g::fill_nan(k, (long long)M * HK_ * 128);
    bf16g::fill_nan(v, (long long)M * HK_ * 128);
    return;
  }
  int ldw = (int)w_strides[0];
  bf16g::QkRope qr;
  qr.qw = qw;
  qr.kw = kw;
  qr.prm = prm;
  qr.cs = reinterpret_cast<const float4 *>(cs);
  qr.S = x_shape[x_ndim - 2];
  qr.HQ = HQ_;
  qr.HK = HK_;
  qr.q = q;
  qr.k = k;
  qr.v = v;
  extern __shared__ __align__(128) unsigned char g_smem[];
  bf16g::gemm_tn<BM_, BN_, WARPS_M_, WARPS_N_, STAGES_, GROUP_N_, 5, RASTER_>(
      x, w, q, M, N_, K_, lda, ldw, N_, blockIdx.x, g_smem, nullptr, qr);
