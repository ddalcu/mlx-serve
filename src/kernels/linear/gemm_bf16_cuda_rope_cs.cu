  // (cos, sin) of MLX's rope angle for position pos and frequency i < 64 (rope.cu rope_impl, non-traditional,
  // offset 0), written as [S, 64, 2] f32 for the qkv GEMM's norm + rope epilogue. S comes from x's shape [B, S, K].
  // The expressions are MLX's, so the angle and its cos and sin round as MLX's rope does.
  const int S = x_shape[x_ndim - 2];
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= S * 64) return;
  int i = idx % 64, pos = idx / 64;
  float base = prm[1], scale = prm[2];
  float d = static_cast<float>(i) / static_cast<float>(64);
  float inv_freq = ::exp2f(-d * base);
  float L = scale * static_cast<float>(pos);
  float theta = L * inv_freq;
  float costheta = ::cosf(theta);
  float sintheta = ::sinf(theta);
  cs[2 * idx] = costheta;
  cs[2 * idx + 1] = sintheta;
