    // The next token reads the state serial decoding stored (StT), not the f32.
    vec<StT, 4> sv = vec<StT, 4>(static_cast<StT>(st[j][0]), static_cast<StT>(st[j][1]), static_cast<StT>(st[j][2]), static_cast<StT>(st[j][3]));
    for (int i = 0; i < 4; ++i) st[j][i] = float(sv[i]);
    if (t + 1 < TL) {
      size_t sbase = ((size_t)t * SB + sr) * (size_t)(HV * DV * DK) + ((size_t)hv * DV + dv) * DK + lane * 4;
      *(device vec<StT, 4>*)(state_seq + sbase) = sv;
    }
  }
}
for (int j = 0; j < R; ++j) {
  size_t base = st_b + ((size_t)hv * DV + row0 + j) * DK + lane * 4;
  *(device vec<StT, 4>*)(state_out + base) = vec<StT, 4>(static_cast<StT>(st[j][0]), static_cast<StT>(st[j][1]), static_cast<StT>(st[j][2]), static_cast<StT>(st[j][3]));
}