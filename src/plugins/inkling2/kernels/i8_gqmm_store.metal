// The down GEMM's store: Y [pairs, 1, N] T in the sorted pairs' order, as the bf16 gather leaves it for `sum`.
if (live) {
#pragma clang loop unroll(full)
  for (short n = 0; n < 4; n++) {
#pragma clang loop unroll(full)
    for (short r = 0; r < 2; r++) {
      const int lr = rs + int(fm) + 8 * r;
      if (lr < tile_rows) {
        vec<T, 4> v;
#pragma clang loop unroll(full)
        for (short c = 0; c < 4; c++) v[c] = T(acc[8 * n + 4 * r + c]);
        *(device vec<T, 4>*)(Y + size_t(row_start + lr) * N + n0 + cs + 16 * n + fn) = v;
      }
    }
  }
}
