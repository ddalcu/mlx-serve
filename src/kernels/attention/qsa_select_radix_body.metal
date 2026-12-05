uint pref = 0u;
uint fixed = 0u;
uint need = KTOP;
uint T = 0u;
uint need_eq = 0u;

for (uint lv = 0u; lv < NLEV; ++lv) {
  const uint width = (DIGITS == 8) ? 8u : ((lv == 2u) ? 10u : 11u);
  const uint nbins = 1u << width;
  const uint shift = 32u - fixed - width;
  const uint hi_b  = (fixed == 0u) ? 31u : (32u - fixed);

  for (uint b = tid; b < nbins; b += TGN) metal::atomic_store_explicit(&hist[b], 0u, metal::memory_order_relaxed);
  if (tid == 0u) { sh[0] = 0u; sh[1] = 0u; sh[2] = 0u; }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);

  uint last_d = 0xFFFFFFFFu;
  uint run = 0u;
#if SEL_CONTIG
  // Vectorized float4 walk over contiguous scores (4x fewer load ops; exact alignment handling).
  const ulong row_el0 = (ulong)row * (ulong)nb;
  const uint rem0 = (uint)((4ul - ((row_el0 + SEL_LO) & 3ul)) & 3ul);
  const uint vec_lo = metal::min(SEL_LO + rem0, SEL_HI);
  const uint vec_hi = vec_lo + ((SEL_HI - vec_lo) & ~3u);
  if (SEL_LO + tid < vec_lo) {
    msv_qsa_hist_push(msv_qsa_ord(sc[SEL_LO + tid]), fixed, hi_b, pref, shift, nbins, last_d, run, hist);
  }
  const auto sc4_base = scores + row_el0 + vec_lo;
  const uint nvec = (vec_hi - vec_lo) >> 2;
  for (uint v = tid; v < nvec; v += TGN) {
    const float4 fv = msv_qsa_load4(sc4_base + (ulong)v * 4ul);
    const float arr[4] = { fv.x, fv.y, fv.z, fv.w };
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
      msv_qsa_hist_push(msv_qsa_ord(arr[e]), fixed, hi_b, pref, shift, nbins, last_d, run, hist);
    }
  }
  if (vec_hi + tid < SEL_HI) {
    msv_qsa_hist_push(msv_qsa_ord(sc[vec_hi + tid]), fixed, hi_b, pref, shift, nbins, last_d, run, hist);
  }
#else
  for (uint base = SEL_LO; base < SEL_HI; base += TGN) {
    const uint i = base + tid;
    uint u = 0u;
    int out_idx = SENTINEL;
    uint ok = 0u;
    SEL_LOAD(i, u, out_idx, ok)
    if (ok != 0u) {
      msv_qsa_hist_push(u, fixed, hi_b, pref, shift, nbins, last_d, run, hist);
    }
  }
#endif
  if (run != 0u) metal::atomic_fetch_add_explicit(&hist[last_d], run, metal::memory_order_relaxed);
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const uint chunk = nbins / SIMDW;
    const uint base  = nbins - (lane + 1u) * chunk;
    uint tot = 0u;
    for (uint j = 0u; j < chunk; ++j) tot += metal::atomic_load_explicit(&hist[base + j], metal::memory_order_relaxed);
    const uint pre = metal::simd_prefix_exclusive_sum(tot);
    if (pre < need && need <= pre + tot) {
      uint acc = pre;
      for (uint jj = chunk; jj > 0u; --jj) {
        const uint bidx = base + jj - 1u;
        const uint c = metal::atomic_load_explicit(&hist[bidx], metal::memory_order_relaxed);
        if (acc + c >= need) { sh[0] = bidx; sh[1] = acc; sh[2] = c; break; }
        acc += c;
      }
    }
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  const uint d_sel   = sh[0];
  const uint above_w = sh[1];
  const uint cnt_d   = sh[2];
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);

  need = need - above_w;
  pref = (pref << width) | d_sel;
  fixed += width;
  if (cnt_d == need || fixed >= 32u) {
    T = (fixed >= 32u) ? pref : (pref << (32u - fixed));
    need_eq = need;
    break;
  }
}

for (uint base = 0u; base < KTOP; base += TGN) {
  const uint i = base + tid;
  if (i < KTOP) outp[i] = SENTINEL;
}
threadgroup_barrier(metal::mem_flags::mem_device);

constexpr uint EPT = SEL_CONTIG ? 4u : 1u;
uint run_gt = 0u;
uint run_eq = 0u;
#if SEL_CONTIG
const ulong c_row_el0 = (ulong)row * (ulong)nb;
#endif
for (uint base = SEL_LO; base < SEL_HI; base += TGN * EPT) {
  const uint i0 = base + tid * EPT;
  uint gmask = 0u;
  uint emask = 0u;
  int out_ids[EPT];
#if SEL_CONTIG
  if (i0 + 4u <= SEL_HI && ((c_row_el0 + i0) & 3ul) == 0ul) {
    const float4 fv = msv_qsa_load4(scores + c_row_el0 + i0);
    const float arr[4] = { fv.x, fv.y, fv.z, fv.w };
    #pragma unroll
    for (uint e = 0u; e < 4u; ++e) {
      const uint u = msv_qsa_ord(arr[e]);
      out_ids[e] = int(i0 + e);
      if (u > T) gmask |= (1u << e);
      else if (u == T) emask |= (1u << e);
    }
  } else {
    #pragma unroll
    for (uint e = 0u; e < 4u; ++e) {
      out_ids[e] = int(i0 + e);
      if (i0 + e < SEL_HI) {
        const uint u = msv_qsa_ord(sc[i0 + e]);
        if (u > T) gmask |= (1u << e);
        else if (u == T) emask |= (1u << e);
      }
    }
  }
#else
  {
    uint u = 0u;
    int out_idx = SENTINEL;
    uint ok = 0u;
    SEL_LOAD(i0, u, out_idx, ok)
    out_ids[0] = out_idx;
    if (ok != 0u) {
      if (u > T) gmask = 1u;
      else if (u == T) emask = 1u;
    }
  }
#endif
  const uint gtf = metal::popcount(gmask);
  const uint ec  = metal::popcount(emask);
  const uint pg = metal::simd_prefix_exclusive_sum(gtf);
  const uint pe = metal::simd_prefix_exclusive_sum(ec);
  const uint sg_g = metal::simd_sum(gtf);
  const uint sg_e = metal::simd_sum(ec);
  if (lane == 0u) { sgs[sg] = sg_g; sgs[NSIMD + sg] = sg_e; }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  uint off_g = 0u, off_e = 0u, tot_g = 0u, tot_e = 0u;
  {
    const uint a = (lane < NSIMD) ? sgs[lane] : 0u;
    const uint b = (lane < NSIMD) ? sgs[NSIMD + lane] : 0u;
    const uint pa = metal::simd_prefix_exclusive_sum(a);
    const uint pb = metal::simd_prefix_exclusive_sum(b);
    off_g = metal::simd_shuffle(pa, sg);
    off_e = metal::simd_shuffle(pb, sg);
    tot_g = metal::simd_sum(a);
    tot_e = metal::simd_sum(b);
  }
  if ((gmask | emask) != 0u) {
    uint gb = run_gt + off_g + pg;
    uint eb = run_eq + off_e + pe;
    #pragma unroll
    for (uint e = 0u; e < EPT; ++e) {
      if ((gmask & (1u << e)) != 0u) {
        const uint pos = gb + metal::min(eb, need_eq);
        if (pos < KTOP) outp[pos] = out_ids[e];
        gb += 1u;
      } else if ((emask & (1u << e)) != 0u) {
        if (eb < need_eq) {
          const uint pos = gb + eb;
          if (pos < KTOP) outp[pos] = out_ids[e];
        }
        eb += 1u;
      }
    }
  }
  run_gt += tot_g;
  run_eq += tot_e;
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  if (run_gt + metal::min(run_eq, need_eq) >= KTOP) break;
}
