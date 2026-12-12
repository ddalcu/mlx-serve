  // V tile: uint4 copies (element loads when `v_vec` is false) straight
  // into the row-major staging.
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  for (int i = tix; i < BK * (BD / 8); i += NT) {
    const int r = i >> 5;
    const int c8 = i & 31;
    uint4 w = uint4(0);
    if (r < rows_k) {
      const int pos = msv_qsa_pos(blk, t0 + r, sel_len, tail_start, RATIO, blS[2]);
#ifdef QSA_TWO_SEG
      if (pos < pL) {
        const long rb = pv_base + (long)pos * pvS[2];
        if (pv_vec) {
          w = *((const device uint4*)(pv + rb) + c8);
        } else {
          T e[8];
          for (int j = 0; j < 8; ++j) e[j] = pv[rb + (long)(c8 * 8 + j) * pvS[3]];
          w = msv_pack8(e);
        }
      } else {
        const long rb = vq_base + (long)(pos - pL) * vqS[2];
        if (v_vec) {
          w = *((const device uint4*)(vq + rb) + c8);
        } else {
          T e[8];
          for (int j = 0; j < 8; ++j) e[j] = vq[rb + (long)(c8 * 8 + j) * vqS[3]];
          w = msv_pack8(e);
        }
      }
#else
      const long rb = vq_base + (long)pos * vqS[2];
      if (v_vec) {
        w = *((const device uint4*)(vq + rb) + c8);
      } else {
        T e[8];
        for (int j = 0; j < 8; ++j) e[j] = vq[rb + (long)(c8 * 8 + j) * vqS[3]];
        w = msv_pack8(e);
      }
#endif
    }
    *((threadgroup uint4*)(Vs + r * LDV) + c8) = w;
  }
