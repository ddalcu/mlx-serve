if (sg < 3 && (sg == 2 || hv % GRP == 0)) {
  uint cb = sg == 0 ? hk * DK : (sg == 1 ? HK * DK + hk * DK : 2 * HK * DK + hv * DV);
  for (int i = 0; i < 4; ++i) {
    uint ch = cb + lane * 4 + i;
    for (int w = 0; w < 3 + TL; ++w) conv_in[(size_t)sr * (3 + TL) * C + w * C + ch] = w < 3 ? conv_state[cs_b + w * C + ch] : qkv[qkv_b + (w - 3) * QSTEP + ch];
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg < TL) {
  float xs[4];
  float sumsq = 0.0f;
  for (int i = 0; i < 4; ++i) { xs[i] = ys[sg][lane * 4 + i]; sumsq += xs[i] * xs[i]; }
  sumsq = simd_sum(sumsq);
  float inv = metal::precise::rsqrt(sumsq / float(DV) + eps);
  size_t base = ((size_t)(b * TL + sg) * HV + hv) * DV + lane * 4;
#ifdef MSV_GDN_JOINED
  size_t z_base = ((size_t)b * TL + sg) * ZSTRIDE + ZOFF + (size_t)hv * DV + lane * 4;
#else
  size_t z_base = base;
#endif
  for (int i = 0; i < 4; ++i) {
    const T normed = norm_w[lane * 4 + i] * T(xs[i] * inv);
    const T zv = z[z_base + i];
    T sy = T(1) / (T(1) + metal::exp(metal::abs(zv))); T sig = zv < T(0) ? sy : T(1) - sy;
    gated[base + i] = SWISH ? (zv * sig) * normed : normed * sig;
  }
}