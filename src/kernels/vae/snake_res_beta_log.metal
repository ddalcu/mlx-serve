const int L = x_shape[1];
const int C = x_shape[2];
const int c = int(thread_position_in_grid.x) * 4;
const int t0 = int(thread_position_in_grid.y) * TSTEP;
if (c >= C || t0 >= L) return;

const float4 ea = exp(float4(log_alpha[c], log_alpha[c + 1], log_alpha[c + 2], log_alpha[c + 3]));
const float4 eb = exp(float4(log_beta[c], log_beta[c + 1], log_beta[c + 2], log_beta[c + 3])) + 1.0e-9f;
const float4 bv = HAS_BIAS ? float4(float(bias[c]), float(bias[c + 1]), float(bias[c + 2]), float(bias[c + 3])) : float4(0.0f);

for (int i = 0; i < TSTEP; ++i) {
  const int t = t0 + i;
  if (t >= L) break;
  const size_t off = (size_t)t * (size_t)C + (size_t)c;
  float4 xf = float4(float(x[off]), float(x[off + 1]), float(x[off + 2]), float(x[off + 3]));
  if (HAS_BIAS) xf = float4(vec<T, 4>(xf + bv));
  const float4 rv = float4(float(res[off]), float(res[off + 1]), float(res[off + 2]), float(res[off + 3]));
  const vec<T, 4> sv = vec<T, 4>(rv + xf);
  *(device vec<T, 4>*)(sum_out + off) = sv;
  const float4 sf = float4(sv);
  const float4 ax = sf * ea;
  const float4 sn = select(float4(NAN), sin(ax), isfinite(ax));
  const float4 yf = sf + (sn * sn) / eb;
  *(device vec<T, 4>*)(y + off) = vec<T, 4>(yf);
}
