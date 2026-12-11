uint pref = 0u;
uint fixed = 0u;
uint need = KTOP;
uint T = 0u;
uint need_eq = 0u;
bool used_tg_fast = false;
uint n_cand = 0u;

for (uint lv = 0u; lv < NLEV; ++lv) {
  const uint width = (DIGITS == 8) ? 8u : ((lv == 2u) ? 10u : 11u);
  const uint nbins = 1u << width;
  const uint shift = 32u - fixed - width;
  const uint hi_b  = (fixed == 0u) ? 31u : (32u - fixed);

  for (uint b = tid; b < nbins; b += TGN) metal::atomic_store_explicit(&scratch.hist[b], 0u, metal::memory_order_relaxed);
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
    msv_qsa_hist_push(msv_qsa_ord(sc[SEL_LO + tid]), fixed, hi_b, pref, shift, nbins, last_d, run, scratch.hist);
  }
  const auto sc4_base = scores + row_el0 + vec_lo;
  const uint nvec = (vec_hi - vec_lo) >> 2;
  for (uint v = tid; v < nvec; v += TGN) {
    const float4 fv = msv_qsa_load4(sc4_base + (ulong)v * 4ul);
    const float arr[4] = { fv.x, fv.y, fv.z, fv.w };
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
      msv_qsa_hist_push(msv_qsa_ord(arr[e]), fixed, hi_b, pref, shift, nbins, last_d, run, scratch.hist);
    }
  }
  if (vec_hi + tid < SEL_HI) {
    msv_qsa_hist_push(msv_qsa_ord(sc[vec_hi + tid]), fixed, hi_b, pref, shift, nbins, last_d, run, scratch.hist);
  }
#else
  for (uint base = SEL_LO; base < SEL_HI; base += TGN) {
    const uint i = base + tid;
    uint u = 0u;
    int out_idx = SENTINEL;
    uint ok = 0u;
    SEL_LOAD(i, u, out_idx, ok)
    if (ok != 0u) {
      msv_qsa_hist_push(u, fixed, hi_b, pref, shift, nbins, last_d, run, scratch.hist);
    }
  }
#endif
  if (run != 0u) metal::atomic_fetch_add_explicit(&scratch.hist[last_d], run, metal::memory_order_relaxed);
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const uint chunk = nbins / SIMDW;
    const uint base  = nbins - (lane + 1u) * chunk;
    uint tot = 0u;
    for (uint j = 0u; j < chunk; ++j) tot += metal::atomic_load_explicit(&scratch.hist[base + j], metal::memory_order_relaxed);
    const uint pre = metal::simd_prefix_exclusive_sum(tot);
    if (pre < need && need <= pre + tot) {
      uint acc = pre;
      for (uint jj = chunk; jj > 0u; --jj) {
        const uint bidx = base + jj - 1u;
        const uint c = metal::atomic_load_explicit(&scratch.hist[bidx], metal::memory_order_relaxed);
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

  // Early threadgroup compaction: when all elements >= (pref << (32 - fixed)) fit in
  // CAND_CAP, do one final barrier-free uniform DRAM scan into scratch.cand (reusing
  // scratch.hist), finish the remaining bits on tg_hist[256], and bitonic-sort by index
  // to preserve exact ascending order and smallest-index tie-breaking.
  const uint total_ge = (KTOP - need) + cnt_d;
  if (CAND_CAP > 0u && total_ge <= CAND_CAP && (SEL_HI - SEL_LO) > CAND_CAP) {
    const uint thresh_hi = pref << (32u - fixed);
    if (tid == 0u) metal::atomic_store_explicit(&tg_hist[0], 0u, metal::memory_order_relaxed);
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

#if SEL_CONTIG
    if (SEL_LO + tid < vec_lo) {
      const uint u = msv_qsa_ord(sc[SEL_LO + tid]);
      if (u >= thresh_hi) {
        const uint wp = metal::atomic_fetch_add_explicit(&tg_hist[0], 1u, metal::memory_order_relaxed);
        scratch.cand.ord[wp] = u;
        scratch.cand.idx[wp] = int(SEL_LO + tid);
      }
    }
    for (uint base_v = 0u; base_v < nvec; base_v += TGN) {
      const uint v = base_v + tid;
      uint m = 0u;
      uint u0 = 0u, u1 = 0u, u2 = 0u, u3 = 0u;
      if (v < nvec) {
        const float4 fv = msv_qsa_load4(sc4_base + (ulong)v * 4ul);
        u0 = msv_qsa_ord(fv.x);
        u1 = msv_qsa_ord(fv.y);
        u2 = msv_qsa_ord(fv.z);
        u3 = msv_qsa_ord(fv.w);
        m = ((u0 >= thresh_hi) ? 1u : 0u) | ((u1 >= thresh_hi) ? 2u : 0u)
          | ((u2 >= thresh_hi) ? 4u : 0u) | ((u3 >= thresh_hi) ? 8u : 0u);
      }
      const uint pc = metal::popcount(m);
      const uint sg_tot = metal::simd_sum(pc);
      if (sg_tot != 0u) {
        uint sg_base = 0u;
        if (lane == 0u) sg_base = metal::atomic_fetch_add_explicit(&tg_hist[0], sg_tot, metal::memory_order_relaxed);
        sg_base = metal::simd_broadcast_first(sg_base);
        uint wp = sg_base + metal::simd_prefix_exclusive_sum(pc);
        const uint i0 = vec_lo + v * 4u;
        if (m & 1u) { scratch.cand.ord[wp] = u0; scratch.cand.idx[wp] = int(i0 + 0u); wp += 1u; }
        if (m & 2u) { scratch.cand.ord[wp] = u1; scratch.cand.idx[wp] = int(i0 + 1u); wp += 1u; }
        if (m & 4u) { scratch.cand.ord[wp] = u2; scratch.cand.idx[wp] = int(i0 + 2u); wp += 1u; }
        if (m & 8u) { scratch.cand.ord[wp] = u3; scratch.cand.idx[wp] = int(i0 + 3u); wp += 1u; }
      }
    }
    if (vec_hi + tid < SEL_HI) {
      const uint u = msv_qsa_ord(sc[vec_hi + tid]);
      if (u >= thresh_hi) {
        const uint wp = metal::atomic_fetch_add_explicit(&tg_hist[0], 1u, metal::memory_order_relaxed);
        scratch.cand.ord[wp] = u;
        scratch.cand.idx[wp] = int(vec_hi + tid);
      }
    }
#else
    for (uint base = SEL_LO; base < SEL_HI; base += TGN) {
      const uint i = base + tid;
      uint u = 0u;
      int out_idx = SENTINEL;
      uint ok = 0u;
      SEL_LOAD(i, u, out_idx, ok)
      const uint hit = (ok != 0u && u >= thresh_hi) ? 1u : 0u;
      const uint sg_tot = metal::simd_sum(hit);
      if (sg_tot != 0u) {
        uint sg_base = 0u;
        if (lane == 0u) sg_base = metal::atomic_fetch_add_explicit(&tg_hist[0], sg_tot, metal::memory_order_relaxed);
        sg_base = metal::simd_broadcast_first(sg_base);
        const uint pre = metal::simd_prefix_exclusive_sum(hit);
        if (hit != 0u) {
          const uint wp = sg_base + pre;
          scratch.cand.ord[wp] = u;
          scratch.cand.idx[wp] = out_idx;
        }
      }
    }
#endif
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    n_cand = metal::atomic_load_explicit(&tg_hist[0], metal::memory_order_relaxed);
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    used_tg_fast = true;

    while (fixed < 32u) {
      const uint rem_bits = 32u - fixed;
      const uint w2 = metal::min(rem_bits, 8u);
      const uint nb2 = 1u << w2;
      const uint sh2 = 32u - fixed - w2;
      const uint hb2 = 32u - fixed;
      for (uint b = tid; b < nb2; b += TGN)
        metal::atomic_store_explicit(&tg_hist[b], 0u, metal::memory_order_relaxed);
      if (tid == 0u) { sh[0] = 0u; sh[1] = 0u; sh[2] = 0u; }
      threadgroup_barrier(metal::mem_flags::mem_threadgroup);

      for (uint i = tid; i < n_cand; i += TGN) {
        const uint u = scratch.cand.ord[i];
        if ((u >> hb2) == pref) {
          const uint d = (u >> sh2) & (nb2 - 1u);
          metal::atomic_fetch_add_explicit(&tg_hist[d], 1u, metal::memory_order_relaxed);
        }
      }
      threadgroup_barrier(metal::mem_flags::mem_threadgroup);

      if (sg == 0u) {
        const uint chunk = (nb2 >= SIMDW) ? (nb2 / SIMDW) : 1u;
        const bool active = (nb2 >= SIMDW) || (lane < nb2);
        const uint base  = active ? (nb2 - (lane + 1u) * chunk) : 0u;
        uint tot = 0u;
        if (active) {
          for (uint j = 0u; j < chunk; ++j) tot += metal::atomic_load_explicit(&tg_hist[base + j], metal::memory_order_relaxed);
        }
        const uint pre = metal::simd_prefix_exclusive_sum(tot);
        if (active && pre < need && need <= pre + tot) {
          uint acc = pre;
          for (uint jj = chunk; jj > 0u; --jj) {
            const uint bidx = base + jj - 1u;
            const uint c = metal::atomic_load_explicit(&tg_hist[bidx], metal::memory_order_relaxed);
            if (acc + c >= need) { sh[0] = bidx; sh[1] = acc; sh[2] = c; break; }
            acc += c;
          }
        }
      }
      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
      const uint d2 = sh[0], ab2 = sh[1], cd2 = sh[2];
      threadgroup_barrier(metal::mem_flags::mem_threadgroup);

      need -= ab2;
      pref = (pref << w2) | d2;
      fixed += w2;
      if (cd2 == need || fixed >= 32u) {
        T = (fixed >= 32u) ? pref : (pref << (32u - fixed));
        need_eq = need;
        break;
      }
    }

    uint np2 = 1u;
    while (np2 < n_cand) np2 <<= 1u;
    for (uint i = n_cand + tid; i < np2; i += TGN) {
      scratch.cand.idx[i] = SENTINEL;
      scratch.cand.ord[i] = 0u;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    for (uint k = 2u; k <= np2; k <<= 1u) {
      for (uint j = k >> 1u; j > 0u; j >>= 1u) {
        for (uint p = tid; p < (np2 >> 1u); p += TGN) {
          const uint block = p & ~(j - 1u);
          const uint lo = (block << 1u) + (p & (j - 1u));
          const uint hi = lo | j;
          const bool asc = ((lo & k) == 0u);
          const int ilo = scratch.cand.idx[lo];
          const int ihi = scratch.cand.idx[hi];
          if ((asc && ilo > ihi) || (!asc && ilo < ihi)) {
            scratch.cand.idx[lo] = ihi;
            scratch.cand.idx[hi] = ilo;
            const uint olo = scratch.cand.ord[lo];
            scratch.cand.ord[lo] = scratch.cand.ord[hi];
            scratch.cand.ord[hi] = olo;
          }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
      }
    }
    break;
  }
}

for (uint base = 0u; base < KTOP; base += TGN) {
  const uint i = base + tid;
  if (i < KTOP) outp[i] = SENTINEL;
}
threadgroup_barrier(metal::mem_flags::mem_device);

if (used_tg_fast) {
  uint run_gt = 0u;
  uint run_eq = 0u;
  for (uint base = 0u; base < n_cand; base += TGN) {
    const uint i = base + tid;
    uint gt = 0u;
    uint eq = 0u;
    int cid = SENTINEL;
    if (i < n_cand) {
      const uint u = scratch.cand.ord[i];
      cid = scratch.cand.idx[i];
      if (u > T) gt = 1u;
      else if (u == T) eq = 1u;
    }
    const uint pg = metal::simd_prefix_exclusive_sum(gt);
    const uint pe = metal::simd_prefix_exclusive_sum(eq);
    const uint sg_g = metal::simd_sum(gt);
    const uint sg_e = metal::simd_sum(eq);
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
    if (gt != 0u) {
      const uint pos = (run_gt + off_g + pg) + metal::min(run_eq + off_e + pe, need_eq);
      if (pos < KTOP) outp[pos] = cid;
    } else if (eq != 0u) {
      const uint eb = run_eq + off_e + pe;
      if (eb < need_eq) {
        const uint pos = (run_gt + off_g + pg) + eb;
        if (pos < KTOP) outp[pos] = cid;
      }
    }
    run_gt += tot_g;
    run_eq += tot_e;
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (run_gt + metal::min(run_eq, need_eq) >= KTOP) break;
  }
} else {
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
}
