// group_norm_silu.metal on CUDA: a thread per 4 channels of a pixel, O = silu((x - mean) * rstd * W + BI) in f32, rounded
// once to O's dtype.
const int C = X_shape[3];
const size_t image = (size_t)X_shape[1] * X_shape[2] * C;
const size_t e = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
if (e >= image * X_shape[0]) return;
const int c0 = e % C;
const size_t at = (e / image * GROUPS + c0 / (C / GROUPS)) * 2;
const float mean = ST[at], rstd = ST[at + 1];
#pragma unroll
for (int i = 0; i < 4; ++i) {
  const float y = (static_cast<float>(X[e + i]) - mean) * rstd * W[c0 + i] + BI[c0 + i];
  O[e + i] = y / (1.0f + expf(-y));
}
