// The CUDA twin of snake_res_beta_log.metal: sum = res + (x + bias); y = snake(sum), f32 math, one pass.
const int L = x_shape[1];
const int C = x_shape[2];
const int c = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
const int t0 = (int)(blockIdx.y * blockDim.y + threadIdx.y) * TSTEP;
if (c >= C || t0 >= L) return;
float ea[4], eb[4], bv[4];
for (int i = 0; i < 4; ++i) {
  ea[i] = expf(log_alpha[c + i]);
  eb[i] = expf(log_beta[c + i]) + 1.0e-9f;
  bv[i] = HAS_BIAS ? static_cast<float>(bias[c + i]) : 0.0f;
}
for (int it = 0; it < TSTEP; ++it) {
  const int t = t0 + it;
  if (t >= L) break;
  const size_t off = (size_t)t * (size_t)C + (size_t)c;
  for (int i = 0; i < 4; ++i) {
    float xf = static_cast<float>(x[off + i]);
    if (HAS_BIAS) xf = static_cast<float>(static_cast<T>(xf + bv[i]));
    const T sv = static_cast<T>(static_cast<float>(res[off + i]) + xf);
    sum_out[off + i] = sv;
    const float sf = static_cast<float>(sv);
    const float sn = sinf(sf * ea[i]);
    y[off + i] = static_cast<T>(sf + sn * sn / eb[i]);
  }
}
