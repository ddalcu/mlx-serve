// w8a8_gqmm_coop.metal's store: Y [pairs, 1, N] T in the sorted pairs' order, as w8a8_gqmm_store.metal writes it. The
// tile goes out in two halves of 32 rows through threadgroup memory, each row as 16-byte runs: 8 threads a row.
threadgroup float* ot = (threadgroup float*)smem;
for (int h = 0; h < 2; h++) {
  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
  for (short i = 0; i < CAP; i++) {
    const int r = int(xo[i]) / KG - 32 * h;
    if (r >= 0 && r < 32) ot[r * OTP + int(wo[i]) / KG] = acc[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int lr = int(tid) / 8;
  const int c0 = 16 * (int(tid) % 8);
  if (32 * h + lr < tile_rows) {
    device T* dst = Y + size_t(row_start + 32 * h + lr) * N + n0 + c0;
#pragma clang loop unroll(full)
    for (short q = 0; q < 4; q++) {
      vec<T, 4> v;
#pragma clang loop unroll(full)
      for (short c = 0; c < 4; c++) v[c] = T(ot[lr * OTP + c0 + 4 * q + c]);
      *(device vec<T, 4>*)(dst + 4 * q) = v;
    }
  }
}
