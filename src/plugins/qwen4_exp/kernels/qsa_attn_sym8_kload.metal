  // K tile (sym8 gs=16): unpack 8 signed int8 codes * fp16 scale into transposed staging.
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  for (int i = tix; i < BK * (BD / 8); i += NT) {
    const int r = i >> 5;
    const int c8 = i & 31;
    const int cb = c8 * 8;
    T ev[8];
    if (r < rows_k) {
      const int pos = msv_qsa_pos(blk, t0 + r, sel_len, tail_start, RATIO, blS[2]);
      const long wrow = kq_base + (long)pos * kqS[2];
      const int g = cb / GS;
      const float raw_s = float(ksc[ksc_base + (long)pos * kscS[2] + (long)g]);
      const float sj = metal::isfinite(raw_s) ? raw_s : 0.0f;
      const packed_uint2 w = *((const device packed_uint2*)(kq + wrow + (long)(c8 * 2)));
      const char4 lo = as_type<char4>(w[0]);
      const char4 hi = as_type<char4>(w[1]);
      ev[0] = T(float(lo[0]) * sj);
      ev[1] = T(float(lo[1]) * sj);
      ev[2] = T(float(lo[2]) * sj);
      ev[3] = T(float(lo[3]) * sj);
      ev[4] = T(float(hi[0]) * sj);
      ev[5] = T(float(hi[1]) * sj);
      ev[6] = T(float(hi[2]) * sj);
      ev[7] = T(float(hi[3]) * sj);
    } else {
      for (int j = 0; j < 8; ++j) ev[j] = T(0.0f);
    }
    for (int j = 0; j < 8; ++j) Ks[(cb + j) * LDK + r] = ev[j];
  }
