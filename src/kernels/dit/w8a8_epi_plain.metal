auto dT = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), T>();
for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
  auto ids = cT.get_multidimensional_index(i);
  const int n = min(n0 + ids[0], N - 1), m = min(m0 + ids[1], M - 1);
  dT[i] = T(float(cT[i]) * xs[m] * ws[n]);
#ifdef W8A8_BIAS
  dT[i] += bias[n];
#endif
}
if (m0 + BM <= M && n0 + BN <= N) {
  tensor<device T, dextents<int, 2>, tensor_inline> D((device T*)y + (size_t)m0 * N + n0, dextents<int, 2>(N - n0, M - m0), array<int, 2>({1, N}));
  auto dS = D.template slice<BN, BM>(0, 0);
  dT.store(dS);
} else {
  for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
    auto ids = cT.get_multidimensional_index(i);
    const int n = n0 + ids[0], m = m0 + ids[1];
    if (m < M && n < N) y[(size_t)m * N + n] = dT[i];
  }
}
