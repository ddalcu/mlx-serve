// Folded router-logits GEMV, bit-for-bit against the Matmul dispatch it removes.
// A dense bf16 weight is stored [in, out] and at M = 1 matmul.cpp sends
// `x [K] @ w [K, N]` to `gemv_t` with bm4/bn2/sm8/sn4/tm4/tn4 whenever
// 4 <= N < 1024 and K >= 256: a 256-thread group covering 32 output columns,
// each lane holding a (thrM, thrN) tile of 4 K-rows x 4 columns per 128-row
// block, f32 sequential accumulate, a strides-SN*sm butterfly over thrM, then a
// threadgroup exchange across the four sgM subgroups. That threadgroup is eight
// simdgroups; this kernel's TG/32 simdgroups take ceil(8/NSG) of those roles
// each, and one c0 pass covers a 32-column gemv block. Only the mapping of
// lanes to work changes — every add lands in the same order on the same f32
// partials, and the store rounds to TOUT exactly where `out_vec` did.
{
  const uint sg = tid >> 5;
  const uint thrM = lane >> 2;
  const uint thrN = lane & 3u;
  for (uint c0 = 0; c0 < (uint)NE; c0 += 32) {
    // Phase 1: per-role partials, butterfly, then the sgM exchange plane.
    for (uint role = sg; role < 8; role += TG / 32) {
      const uint sgM = role >> 1;
      const uint sgN = role & 1u;
      const uint cn4 = (4 * sgN + thrN) * 4;
      const int bm0 = (int)((8 * sgM + thrM) * 4);
      int out_col = (int)(c0 + cn4);
      float result[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
      if (out_col < NE) {
        out_col = out_col + 4 < NE ? out_col : NE - 4;
        const device bfloat16_t* rx_row = rx + (size_t)row * (size_t)FH;
        const device bfloat16_t* mat = rw;
        int bm = bm0;
        for (int i = 0; i < FH / 128; ++i) {
          float v_coeff[4];
          for (int tm = 0; tm < 4; ++tm) v_coeff[tm] = float(rx_row[bm + tm]);
          for (int tm = 0; tm < 4; ++tm) {
            bfloat16_t inter[4];
            for (int tn = 0; tn < 4; ++tn) inter[tn] = mat[(size_t)(bm + tm) * NE + out_col + tn];
            for (int tn = 0; tn < 4; ++tn) result[tn] += v_coeff[tm] * inter[tn];
          }
          bm += 128;
        }
        if (FH % 128 != 0) {
          for (int tm = 0; tm < 4 && bm + tm < FH; ++tm) {
            const float vc = float(rx_row[bm + tm]);
            bfloat16_t inter[4];
            for (int tn = 0; tn < 4; ++tn) inter[tn] = mat[(size_t)(bm + tm) * NE + out_col + tn];
            for (int tn = 0; tn < 4; ++tn) result[tn] += vc * inter[tn];
          }
        }
      }
      for (int tn = 0; tn < 4; ++tn) {
        for (ushort sm = 4; sm >= 1; sm >>= 1) {
          result[tn] += simd_shuffle_down(result[tn], 4 * sm);
        }
      }
      if (thrM == 0) {
        for (int tn = 0; tn < 4; ++tn) ft[sgM * 36 + cn4 + tn] = result[tn];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Phase 2: the sgM == 0 roles (0 and 1) gather the exchange in order and store.
    for (uint role = sg; role < 2; role += TG / 32) {
      if (thrM == 0) {
        const uint cn4 = (4 * (role & 1u) + thrN) * 4;
        int out_col = (int)(c0 + cn4);
        if (out_col < NE) {
          out_col = out_col + 4 < NE ? out_col : NE - 4;
          float result[4];
          for (int tn = 0; tn < 4; ++tn) result[tn] = ft[cn4 + tn];
          for (uint sgm = 1; sgm < 4; ++sgm) {
            for (int tn = 0; tn < 4; ++tn) result[tn] += ft[sgm * 36 + cn4 + tn];
          }
          for (int tn = 0; tn < 4; ++tn) rk[out_col + tn] = float(TOUT(result[tn]));
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
