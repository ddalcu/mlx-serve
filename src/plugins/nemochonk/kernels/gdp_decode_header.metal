// The gates as MLX's own ops compute them. A bare `metal::log` or `metal::exp` is the fast one in a kernel compiled at
// run time and the precise one in MLX's library, so both are spelled precise here.
inline float nc_softplus(float u) {
  const float x = metal::precise::exp(u);
  const float xp1 = 1.0f + x;
  if (xp1 == 1.0f) return x;
  return x * (metal::precise::log(xp1) / (xp1 - 1.0f));
}
inline float nc_decay(float logit, float bias, float a, float low) {
  const float u = logit + bias;
  const float log_g = -(a * (u <= 20.0f ? nc_softplus(u) : u));
  return metal::precise::exp(metal::isnan(log_g) || log_g > low ? log_g : low);
}
inline float nc_beta(float logit) {
  const float s = 1 / (1 + metal::precise::exp(metal::abs(logit)));
  return logit < 0 ? s : 1 - s;
}
