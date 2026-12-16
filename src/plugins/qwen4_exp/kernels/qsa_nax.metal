// SPDX-License-Identifier: Apache-2.0
// Ported from oMLX (jundot/omlx) omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/qsa_nax.py @ d6b2b92.
// One query and KV head per threadgroup; selected blocks ascend before the causal tail.
// PAIR (GQA 8): rows fm + 8 of the tile are query t + 1's heads; the pair walks the union of the two
// rows' block lists, merged in threadgroup memory, each row masking the keys it did not select.
    // Grid: (query, KV head); 2 simdgroups: sg = which 128-dim half of D.
    // Tensor-unit fragments (MLX NAX layout): each lane holds rows (fm, fm + 8)
    // x columns (fn .. fn + 3) of a 16x16 fragment. Rows are the GQA (8..16)
    // heads of the query, the rest idle; columns of S are keys.
    constexpr int D = 256;
    constexpr int TDH = 8;      // 16-wide head-dim fragments per half
    constexpr int SB = 8;       // blocks (4 tokens each) per step: 32 keys
    constexpr int PV_K = PV_TERMS == 2 ? 32 : 16;
    static_assert(!PAIR || GQA == 8, "a paired tile holds two queries of 8 heads");
    threadgroup float xchg[2][8 * 32];
    threadgroup uint uni[PAIR ? 2 * TOPK + 2 : 1];
    threadgroup ushort dpre[PAIR ? TOPK + 2 : 1];
    threadgroup int sg_tot[2];

#ifdef QSA_NAX_RANGE_SPLIT
    // 1D grid ordering (kvh outer, KV-block slice middle, query pair inner) keeps every
    // active threadgroup inside the same SLC-resident KV address slab.
    const int g0 = int(threadgroup_position_in_grid.x);
    const int nq_grp = (q_shape[2] + (PAIR ? 1 : 0)) / (PAIR ? 2 : 1);
    const int slice_id = g0 / nq_grp;
    const int tq = g0 - slice_id * nq_grp;
    const int kvh = slice_id / NSPLIT;
    const int jsp = slice_id - kvh * NSPLIT;
#else
    const int tq = int(threadgroup_position_in_grid.x);
    const int kvh = int(threadgroup_position_in_grid.y);
#endif
    const ushort dh = simdgroup_index_in_threadgroup;
    const ushort lane = thread_index_in_simdgroup;
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;

#ifdef QSA_QUANT
    const int qL = q_shape[2], kL = kq_shape[2];
#elif defined(QSA_TWO_SEG)
    const int pL = pk_shape[2];
    const int qL = q_shape[2], kL = pL + k_shape[2];
#else
    const int qL = q_shape[2], kL = k_shape[2];
#endif
#if defined(QSA_NAX_SPLIT) && !defined(QSA_NAX_RANGE_SPLIT)
    const int bb = int(threadgroup_position_in_grid.z) / NSPLIT;
    const int jsp = int(threadgroup_position_in_grid.z) % NSPLIT;
#else
    const int bb = int(threadgroup_position_in_grid.z);
#endif
    const float scale2 = scl[0] * 1.44269504089f;
    const int t0 = PAIR ? 2 * tq : tq;           // the tile's (first) query
    const bool has1 = PAIR && t0 + 1 < qL;       // a paired tile's second query (an odd S's last row has none)
    const int p = kL - qL + t0;
    const int complete = (p + 1) >> 2;
    const int nsel = min(TOPK, complete);        // valid selected blocks
    const int ntail = p + 1 - (complete << 2);   // 0..3 tail tokens
    const bool r1_ok = PAIR ? has1 : fm + 8 < GQA; // row fm + 8 is a real head (of query t0 + 1 when paired)
    const int h0 = kvh * GQA + fm;
    const int h1 = PAIR ? h0 : kvh * GQA + (r1_ok ? fm + 8 : fm);
    const int t1 = has1 ? t0 + 1 : t0;

    // Strides (elements): q [1, H, Lq, D], k/v [1, KVH, kL, D]; the last dim is
    // contiguous and rows are 16-byte aligned. Head dims are permuted per lane:
    // fragment pair (2j, 2j + 1) covers the 8 contiguous dims 32 j + 2 fn .. + 7
    // (the first four in fragment 2j) of Q/K and of V/O, so one 16-byte load
    // feeds both fragments. Q and K share the permutation (only the Q K^T
    // summation order changes); O undoes V's at the store.
    const int64_t sqh = q_strides[1], sql = q_strides[2];
    const short fcol = 2 * fn;
#ifdef QSA_QUANT
    const int64_t kq_base = bb * kq_strides[0] + kvh * kq_strides[1];
    const int64_t ksc_base = bb * ksc_strides[0] + kvh * ksc_strides[1];
    const int64_t kbi_base = bb * kbi_strides[0] + kvh * kbi_strides[1];
    const int64_t vq_base = bb * vq_strides[0] + kvh * vq_strides[1];
    const int64_t vsc_base = bb * vsc_strides[0] + kvh * vsc_strides[1];
    const int64_t vbi_base = bb * vbi_strides[0] + kvh * vbi_strides[1];
    const int64_t kq_s2 = kq_strides[2], ksc_s2 = ksc_strides[2], kbi_s2 = kbi_strides[2];
    const int64_t vq_s2 = vq_strides[2], vsc_s2 = vsc_strides[2], vbi_s2 = vbi_strides[2];
    auto load_q8 = [](const device uint* qp, const device bfloat* sp, const device bfloat* bp,
                      int64_t qrow, int64_t srow, int64_t brow, int dim) -> vec<bfloat, 8> {
      const int g = dim / GS;
      const float sc = float(sp[srow + g]);
      const float bi = float(bp[brow + g]);
      vec<bfloat, 8> res;
      if (BITS == 8) {
        const uint w0 = qp[qrow + (dim >> 2)];
        const uint w1 = qp[qrow + (dim >> 2) + 1];
        UNROLL for (short u = 0; u < 4; ++u) {
          res[u] = bfloat(float((w0 >> (u * 8)) & 0xFFu) * sc + bi);
          res[4 + u] = bfloat(float((w1 >> (u * 8)) & 0xFFu) * sc + bi);
        }
      } else if (BITS == 4) {
        const uint w0 = qp[qrow + (dim >> 3)];
        UNROLL for (short u = 0; u < 8; ++u) {
          res[u] = bfloat(float((w0 >> (u * 4)) & 0xFu) * sc + bi);
        }
      } else {
        const uint w0 = qp[qrow + (dim >> 4)] >> ((dim & 15) * 2);
        UNROLL for (short u = 0; u < 8; ++u) {
          res[u] = bfloat(float((w0 >> (u * 2)) & 0x3u) * sc + bi);
        }
      }
      return res;
    };
#else
    const int64_t skl = k_strides[2], svl = v_strides[2];
#ifdef QSA_TWO_SEG
    const int64_t pskl = pk_strides[2], psvl = pv_strides[2];
    const device bfloat* pkb = (const device bfloat*)pk + bb * pk_strides[0] + kvh * pk_strides[1] + dh * 128 + fcol;
    const device bfloat* pvb = (const device bfloat*)pv + bb * pv_strides[0] + kvh * pv_strides[1] + dh * 128 + fcol;
#endif
    const device bfloat* kb = (const device bfloat*)k + bb * k_strides[0] + kvh * k_strides[1] + dh * 128 + fcol;
    const device bfloat* vb = (const device bfloat*)v + bb * v_strides[0] + kvh * v_strides[1] + dh * 128 + fcol;
#endif
    const device bfloat* qp0 = (const device bfloat*)q + bb * q_strides[0] + h0 * sqh + t0 * sql + dh * 128 + fcol;
    const device bfloat* qp1 = (const device bfloat*)q + bb * q_strides[0] + h1 * sqh + t1 * sql + dh * 128 + fcol;
    const device int* blk = blocks + bb * blocks_strides[0] + t0 * blocks_strides[1];

    // Blocks to walk: the selection then the tail; paired, the ascending union of both rows' lists (each list
    // the selection then the tail), an entry the block | row 0's visible tokens << 24 | row 1's << 27.
    int U = nsel + (ntail > 0 ? 1 : 0);
#ifdef QSA_NAX_RANGE_SPLIT
    const int tot_blk = (kL + 3) >> 2;
    const int b_lo = int((int64_t(jsp) * tot_blk) / NSPLIT);
    const int b_hi = int((int64_t(jsp + 1) * tot_blk) / NSPLIT);
    U = 0;
#endif
    if (PAIR) {
      const int tid = dh * 32 + lane;
      const device int* blk1 = blk + blocks_strides[1];
      const int c1 = (p + 2) >> 2;
      const int nsel1 = has1 ? min(TOPK, c1) : 0;
      const int ntail1 = has1 ? p + 2 - (c1 << 2) : 0;
      const int LA_all = nsel + (ntail > 0 ? 1 : 0);
      const int LB_all = nsel1 + (ntail1 > 0 ? 1 : 0);
      auto ea_all = [&](int i) -> int { return i < nsel ? blk[i] : complete; };
      auto eb_all = [&](int j) -> int { return j < nsel1 ? blk1[j] : c1; };
#ifdef QSA_NAX_RANGE_SPLIT
      auto find_a = [&](int target) -> int {
        int lo = 0, hi = LA_all;
        while (lo < hi) {
          const int m = (lo + hi) >> 1;
          if (ea_all(m) < target) lo = m + 1; else hi = m;
        }
        return lo;
      };
      auto find_b = [&](int target) -> int {
        int lo = 0, hi = LB_all;
        while (lo < hi) {
          const int m = (lo + hi) >> 1;
          if (eb_all(m) < target) lo = m + 1; else hi = m;
        }
        return lo;
      };
      const int a0 = find_a(b_lo);
      const int a1 = find_a(b_hi);
      const int b0 = find_b(b_lo);
      const int b1 = find_b(b_hi);
#else
      const int a0 = 0;
      const int a1 = LA_all;
      const int b0 = 0;
      const int b1 = LB_all;
#endif
      const int LA = a1 - a0;
      const int LB = b1 - b0;
      if (LA + LB > 0) {
        auto ea = [&](int i) -> int { return ea_all(a0 + i); };
        auto eb = [&](int j) -> int { return eb_all(b0 + j); };
        auto lowA = [&](int x) -> int {
          int lo = 0, hi = LA;
          while (lo < hi) {
            const int m = (lo + hi) >> 1;
            if (ea(m) < x) lo = m + 1; else hi = m;
          }
          return lo;
        };
        auto lowB = [&](int x) -> int {
          int lo = 0, hi = LB;
          while (lo < hi) {
            const int m = (lo + hi) >> 1;
            if (eb(m) < x) lo = m + 1; else hi = m;
          }
          return lo;
        };
        // dpre[j]: row 1's entries before j that row 0 also lists.
        const int run = (LB + 63) >> 6;
        const int j0 = tid * run;
        uint dup = 0;
        int c = 0;
        for (int r = 0; r < run && j0 + r < LB; ++r) {
          const int x = eb(j0 + r);
          const int l = lowA(x);
          if (l < LA && ea(l) == x) {
            dup |= 1u << r;
            ++c;
          }
        }
        int pre = simd_prefix_exclusive_sum(c);
        const int tot = simd_sum(c);
        if (lane == 0) sg_tot[dh] = tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (dh == 1) pre += sg_tot[0];
        const int dups = sg_tot[0] + sg_tot[1];
        for (int r = 0; r < run && j0 + r < LB; ++r) {
          dpre[j0 + r] = ushort(pre);
          pre += (dup >> r) & 1;
        }
        if (tid == 0) dpre[LB] = ushort(dups);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = tid; i < LA; i += 64) {
          const int x = ea(i);
          const int l = lowB(x);
          const bool both = l < LB && eb(l) == x;
          const uint n0 = (a0 + i) < nsel ? 4 : ntail;
          const uint n1 = both ? ((b0 + l) < nsel1 ? 4 : ntail1) : 0;
          uni[i + l - dpre[l]] = uint(x) | n0 << 24 | n1 << 27;
        }
        for (int j = tid; j < LB; j += 64) {
          const int x = eb(j);
          const int l = lowA(x);
          if (l < LA && ea(l) == x) continue;
          uni[j - dpre[j] + l] = uint(x) | uint((b0 + j) < nsel1 ? 4 : ntail1) << 27;
        }
        U = LA + LB - dups;
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
    const int nsteps = (U + SB - 1) / SB;

    constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
    constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, PV_K, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;
    // Cooperative tensors: element 8 c + i is element i of the c-th 16x16
    // fragment along K (left) / along (K, N) (right) / along N (destination).
    auto qa_ct = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto kb_ct = qk_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    using qa_t = metal::remove_addrspace_t<decltype(qa_ct)>;
    using kb_t = metal::remove_addrspace_t<decltype(kb_ct)>;
    auto pa_ct = pv_op.template get_left_input_cooperative_tensor<PT, bfloat, float>();
    auto vb_ct = pv_op.template get_right_input_cooperative_tensor<PT, bfloat, float>();
    using pa_t = metal::remove_addrspace_t<decltype(pa_ct)>;
    using vb_t = metal::remove_addrspace_t<decltype(vb_ct)>;
    auto set_v = [&](const thread vec<bfloat, 8>& a, const thread vec<bfloat, 8>& b) {
      UNROLL for (short j = 0; j < 4; ++j) {
        vb_ct[j] = a[j];
        vb_ct[4 + j] = b[j];
        vb_ct[8 + j] = a[4 + j];
        vb_ct[12 + j] = b[4 + j];
        if (PV_K == 32) {
          vb_ct[16 + j] = a[j];
          vb_ct[20 + j] = b[j];
          vb_ct[24 + j] = a[4 + j];
          vb_ct[28 + j] = b[4 + j];
        }
      }
    };
    auto nonfinite_v = [](const thread vec<bfloat, 8>& x) -> bool {
      constexpr uint exponent = 0x7F80u;
      const uint4 bits = as_type<uint4>(x);
      return any((bits & exponent) == exponent) || any(((bits >> 16) & exponent) == exponent);
    };
    // O over this half of D: of<j> holds dim fragments (2 j, 2 j + 1).
    auto of0 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    auto of1 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    auto of2 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    auto of3 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    UNROLL for (short i = 0; i < 16; ++i) {
      of0[i] = 0.0f;
      of1[i] = 0.0f;
      of2[i] = 0.0f;
      of3[i] = 0.0f;
    }
    float max_s[2] = {-FLT_MAX, -FLT_MAX};
    float sum_s[2] = {0.0f, 0.0f};

    // Step metadata, prefetched one step ahead: the block of each key row this
    // lane loads (keys 16 (r / 2) + fm + 8 (r % 2) -> slot key / 4) and the
    // number of visible tokens of this lane's S column block (slot 4 f + fn / 4).
    uint nrow_b[4];
    int ncol_n[2][2];  // [fragment][row half]
    auto fetch = [&](int u0) {
      UNROLL for (short r = 0; r < 4; ++r) {
        const int u = u0 + ((16 * (r >> 1) + fm + 8 * (r & 1)) >> 2);
        nrow_b[r] = u < U ? (PAIR ? uni[u] : uint(u < nsel ? blk[u] : complete)) : 0u;
      }
      UNROLL for (short f = 0; f < 2; ++f) {
        const int u = u0 + 4 * f + (fn >> 2);
        if (PAIR) {
          const uint e = u < U ? uni[u] : 0u;
          ncol_n[f][0] = int((e >> 24) & 7u);
          ncol_n[f][1] = int((e >> 27) & 7u);
        } else {
          ncol_n[f][0] = u < nsel ? 4 : (u < U ? ntail : 0);
          ncol_n[f][1] = ncol_n[f][0];
        }
      }
    };
#ifdef QSA_NAX_RANGE_SPLIT
    const int s_lo = 0;
    const int s_hi = nsteps;
    if (s_lo < s_hi) fetch(0);

    for (int step = 0; step < s_hi; ++step) {
#elif defined(QSA_NAX_SPLIT)
    const int steps_per = (nsteps + NSPLIT - 1) / NSPLIT;
    const int s_lo = jsp * steps_per;
    const int s_hi = min(nsteps, s_lo + steps_per);
    if (s_lo < s_hi) fetch(s_lo * SB);

    for (int step = s_lo; step < s_hi; ++step) {
#else
    fetch(0);

    for (int step = 0; step < nsteps; ++step) {
#endif
      // The tail block can extend up to three rows past kL: those keys are
      // masked, but P = 0 must never meet unwritten V (0 * NaN = NaN), so
      // they re-read the last valid row instead.
#ifdef QSA_QUANT
      int kpos[4];
#else
      const device bfloat* kp[4];
      const device bfloat* vp[4];
#endif
      const uint tok = uint(fm & 3);
      uint vlen[4];
      UNROLL for (short r = 0; r < 4; ++r) {
        const uint e = nrow_b[r];
        const int pos = min(int(PAIR ? e & 0xFFFFFFu : e) * 4 + (fm & 3), kL - 1);
        if (PAIR) vlen[r] = e >> 24;
#ifdef QSA_QUANT
        kpos[r] = pos;
#elif defined(QSA_TWO_SEG)
        if (pos < pL) {
          kp[r] = pkb + int64_t(pos) * pskl;
          vp[r] = pvb + int64_t(pos) * psvl;
        } else {
          const int64_t tpos = int64_t(pos - pL);
          kp[r] = kb + tpos * skl;
          vp[r] = vb + tpos * svl;
        }
#else
        kp[r] = kb + int64_t(pos) * skl;
        vp[r] = vb + int64_t(pos) * svl;
#endif
      }
      int nvis[2][2];
      UNROLL for (short f = 0; f < 2; ++f) {
        nvis[f][0] = ncol_n[f][0];
        nvis[f][1] = ncol_n[f][1];
      }
#if defined(QSA_NAX_SPLIT) || defined(QSA_NAX_RANGE_SPLIT)
      if (step + 1 < s_hi) {
#else
      if (step + 1 < nsteps) {
#endif
        fetch((step + 1) * SB);
      }

      // S = Q K^T over this half of D: one 16x32x32 op per 32 head dims.
      auto s_ct = qk_op.template get_destination_cooperative_tensor<qa_t, kb_t, float>();
      UNROLL for (short i = 0; i < 16; ++i) {
        s_ct[i] = 0.0f;
      }
      UNROLL for (short jj = 0; jj < TDH / 2; ++jj) {
        const vec<bfloat, 8> qa = *(const device vec<bfloat, 8>*)(qp0 + 32 * jj);
        const vec<bfloat, 8> qb = r1_ok ? *(const device vec<bfloat, 8>*)(qp1 + 32 * jj) : vec<bfloat, 8>(0);
#ifdef QSA_QUANT
        const int kdim = dh * 128 + 32 * jj + fcol;
        const vec<bfloat, 8> a0 = load_q8(kq, ksc, kbi, kq_base + int64_t(kpos[0]) * kq_s2, ksc_base + int64_t(kpos[0]) * ksc_s2, kbi_base + int64_t(kpos[0]) * kbi_s2, kdim);
        const vec<bfloat, 8> a1 = load_q8(kq, ksc, kbi, kq_base + int64_t(kpos[1]) * kq_s2, ksc_base + int64_t(kpos[1]) * ksc_s2, kbi_base + int64_t(kpos[1]) * kbi_s2, kdim);
        const vec<bfloat, 8> a2 = load_q8(kq, ksc, kbi, kq_base + int64_t(kpos[2]) * kq_s2, ksc_base + int64_t(kpos[2]) * ksc_s2, kbi_base + int64_t(kpos[2]) * kbi_s2, kdim);
        const vec<bfloat, 8> a3 = load_q8(kq, ksc, kbi, kq_base + int64_t(kpos[3]) * kq_s2, ksc_base + int64_t(kpos[3]) * ksc_s2, kbi_base + int64_t(kpos[3]) * kbi_s2, kdim);
#else
        const vec<bfloat, 8> a0 = *(const device vec<bfloat, 8>*)(kp[0] + 32 * jj);
        const vec<bfloat, 8> a1 = *(const device vec<bfloat, 8>*)(kp[1] + 32 * jj);
        const vec<bfloat, 8> a2 = *(const device vec<bfloat, 8>*)(kp[2] + 32 * jj);
        const vec<bfloat, 8> a3 = *(const device vec<bfloat, 8>*)(kp[3] + 32 * jj);
#endif
        UNROLL for (short j = 0; j < 4; ++j) {
          qa_ct[j] = qa[j];
          qa_ct[4 + j] = qb[j];
          qa_ct[8 + j] = qa[4 + j];
          qa_ct[12 + j] = qb[4 + j];
          kb_ct[j] = a0[j];
          kb_ct[4 + j] = a1[j];
          kb_ct[8 + j] = a2[j];
          kb_ct[12 + j] = a3[j];
          kb_ct[16 + j] = a0[4 + j];
          kb_ct[20 + j] = a1[4 + j];
          kb_ct[24 + j] = a2[4 + j];
          kb_ct[28 + j] = a3[4 + j];
        }
        qk_op.run(qa_ct, kb_ct, s_ct);
      }
      vec<float, 8> s[2];
      UNROLL for (short i = 0; i < 8; ++i) {
        s[0][i] = s_ct[i];
        s[1][i] = s_ct[8 + i];
      }

      // Add the other half's partial scores, one 16-key fragment at a time.
      UNROLL for (short f = 0; f < 2; ++f) {
        threadgroup float* mine = xchg[dh];
        const threadgroup float* peer = xchg[1 - dh];
        UNROLL for (short i = 0; i < 8; ++i) {
          mine[lane * 8 + i] = s[f][i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (short i = 0; i < 8; ++i) {
          s[f][i] += peer[lane * 8 + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }

      // Scale and mask: this lane's columns fn..fn+3 of fragment f are the four
      // tokens of one block; the first nvis of them are visible (per row half when paired).
      UNROLL for (short f = 0; f < 2; ++f) {
        UNROLL for (short j = 0; j < 4; ++j) {
          s[f][j] = j < nvis[f][0] ? s[f][j] * scale2 : -INFINITY;
          s[f][4 + j] = j < nvis[f][1] ? s[f][4 + j] * scale2 : -INFINITY;
        }
      }
      // Online softmax per row (rows fm and fm + 8 of the fragments).
      float factor[2];
      UNROLL for (short i = 0; i < 2; ++i) {
        float m = -INFINITY;
        UNROLL for (short f = 0; f < 2; ++f) {
          m = max(m, max(max(s[f][4 * i], s[f][4 * i + 1]), max(s[f][4 * i + 2], s[f][4 * i + 3])));
        }
        m = max(m, simd_shuffle_xor(m, ushort(1)));
        m = max(m, simd_shuffle_xor(m, ushort(8)));
        const float new_max = max(max_s[i], m);
        float rs = 0.0f;
        UNROLL for (short f = 0; f < 2; ++f) {
          UNROLL for (short j = 0; j < 4; ++j) {
            s[f][4 * i + j] = fast::exp2(s[f][4 * i + j] - new_max);
            rs += s[f][4 * i + j];
          }
        }
        rs += simd_shuffle_xor(rs, ushort(1));
        rs += simd_shuffle_xor(rs, ushort(8));
        factor[i] = fast::exp2(max_s[i] - new_max);
        max_s[i] = new_max;
        sum_s[i] = sum_s[i] * factor[i] + rs;
      }
      // O *= factor (exact no-op when every factor of the simdgroup is 1).
      if (simd_any(factor[0] != 1.0f || factor[1] != 1.0f)) {
        UNROLL for (short h = 0; h < 2; ++h) {
          UNROLL for (short j = 0; j < 4; ++j) {
            of0[8 * h + j] *= factor[0];
            of0[8 * h + 4 + j] *= factor[1];
            of1[8 * h + j] *= factor[0];
            of1[8 * h + 4 + j] *= factor[1];
            of2[8 * h + j] *= factor[0];
            of2[8 * h + 4 + j] *= factor[1];
            of3[8 * h + j] *= factor[0];
            of3[8 * h + 4 + j] *= factor[1];
          }
        }
      }
      // O += P V over this half of D (V fragments are [16 keys x 16 dims]).
      // The tensor unit takes P as PV_TERMS pieces of type PT whose sum is P;
      // two pieces are packed along K into one 16x32x32 op.
      UNROLL for (short f = 0; f < 2; ++f) {
        vec<PT, 8> pc[PV_TERMS];
        {
          vec<float, 8> rest = s[f];
          UNROLL for (short tt = 0; tt < PV_TERMS; ++tt) {
            UNROLL for (short i = 0; i < 8; ++i) {
              const PT piece = PT(rest[i]);
              pc[tt][i] = piece;
              rest[i] -= float(piece);
            }
          }
        }
        const uint na = PAIR ? vlen[2 * f] : 0u;
        const uint nb = PAIR ? vlen[2 * f + 1] : 0u;
        const bool shared_a = tok < min(na & 7u, na >> 3);
        const bool shared_b = tok < min(nb & 7u, nb >> 3);
        UNROLL for (short id = 0; id < TDH; id += 2) {
#ifdef QSA_QUANT
          const int vdim = dh * 128 + 16 * id + fcol;
          const vec<bfloat, 8> ra = load_q8(vq, vsc, vbi, vq_base + int64_t(kpos[2 * f]) * vq_s2, vsc_base + int64_t(kpos[2 * f]) * vsc_s2, vbi_base + int64_t(kpos[2 * f]) * vbi_s2, vdim);
          const vec<bfloat, 8> rb = load_q8(vq, vsc, vbi, vq_base + int64_t(kpos[2 * f + 1]) * vq_s2, vsc_base + int64_t(kpos[2 * f + 1]) * vsc_s2, vbi_base + int64_t(kpos[2 * f + 1]) * vbi_s2, vdim);
#else
          const vec<bfloat, 8> ra = *(const device vec<bfloat, 8>*)(vp[2 * f] + 16 * id);
          const vec<bfloat, 8> rb = *(const device vec<bfloat, 8>*)(vp[2 * f + 1] + 16 * id);
#endif
          thread auto& of = id == 0 ? of0 : id == 2 ? of1 : id == 4 ? of2 : of3;
          const bool mask_v = PAIR && simd_any((!shared_a && nonfinite_v(ra)) || (!shared_b && nonfinite_v(rb)));
          if (!mask_v) set_v(ra, rb);
          UNROLL for (short tt = 0; tt < PV_TERMS; tt += PV_K / 16) {
            UNROLL for (short i = 0; i < 8; ++i) {
              pa_ct[i] = pc[tt][i];
              if (PV_K == 32) {
                pa_ct[8 + i] = pc[tt + 1][i];
              }
            }
            if (!mask_v) {
              pv_op.run(pa_ct, vb_ct, of);
              continue;
            }
            // A zero probability cannot mask a non-finite V. Keep only the rows from each half's masked product.
            auto masked = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
            UNROLL for (short half_idx = 0; half_idx < 2; ++half_idx) {
              const short shift = 3 * half_idx;
              set_v(tok < ((na >> shift) & 7u) ? ra : vec<bfloat, 8>(0),
                    tok < ((nb >> shift) & 7u) ? rb : vec<bfloat, 8>(0));
              UNROLL for (short i = 0; i < 16; ++i) {
                masked[i] = of[i];
              }
              pv_op.run(pa_ct, vb_ct, masked);
              UNROLL for (short j = 0; j < 4; ++j) {
                of[4 * half_idx + j] = masked[4 * half_idx + j];
                of[8 + 4 * half_idx + j] = masked[8 + 4 * half_idx + j];
              }
            }
          }
        }
      }
    }

#ifdef QSA_NAX_RANGE_SPLIT
    const bool empty = (s_lo >= s_hi);
    UNROLL for (short i = 0; i < 2; ++i) {
      if (i == 1 && !r1_ok) {
        continue;
      }
      const size_t pidx = ((size_t(bb) * q_shape[1] + size_t(i == 0 ? h0 : h1)) * size_t(qL) + size_t(i == 0 ? t0 : t1)) * size_t(NSPLIT) + size_t(jsp);
      device float* o = pacc + pidx * D + dh * 128 + fcol;
      const bool has_w = !empty && (sum_s[i] > 0.0f || metal::isnan(max_s[i]) || metal::isnan(sum_s[i]));
      if (dh == 0 && fn == 0) {
        pml[pidx * 2]     = has_w ? max_s[i] : -INFINITY;
        pml[pidx * 2 + 1] = has_w ? sum_s[i] : 0.0f;
      }
      if (has_w) {
        UNROLL for (short jj = 0; jj < TDH / 2; ++jj) {
          float4 w0, w1;
          UNROLL for (short j = 0; j < 4; ++j) {
            float e0, e1;
            if (jj == 0) { e0 = of0[4 * i + j]; e1 = of0[8 + 4 * i + j]; }
            else if (jj == 1) { e0 = of1[4 * i + j]; e1 = of1[8 + 4 * i + j]; }
            else if (jj == 2) { e0 = of2[4 * i + j]; e1 = of2[8 + 4 * i + j]; }
            else { e0 = of3[4 * i + j]; e1 = of3[8 + 4 * i + j]; }
            w0[j] = e0;
            w1[j] = e1;
          }
          *(device float4*)(o + 32 * jj)     = w0;
          *(device float4*)(o + 32 * jj + 4) = w1;
        }
      }
    }
#elif defined(QSA_NAX_SPLIT)
    const bool empty = (s_lo >= s_hi);
    UNROLL for (short i = 0; i < 2; ++i) {
      if (i == 1 && !r1_ok) {
        continue;
      }
      const size_t pidx = ((size_t(bb) * q_shape[1] + size_t(i == 0 ? h0 : h1)) * size_t(qL) + size_t(i == 0 ? t0 : t1)) * size_t(NSPLIT) + size_t(jsp);
      device float* o = pacc + pidx * D + dh * 128 + fcol;
      if (dh == 0 && fn == 0) {
        pml[pidx * 2]     = empty ? -INFINITY : max_s[i];
        pml[pidx * 2 + 1] = empty ? 0.0f      : sum_s[i];
      }
      UNROLL for (short jj = 0; jj < TDH / 2; ++jj) {
        float4 w0, w1;
        UNROLL for (short j = 0; j < 4; ++j) {
          float e0, e1;
          if (jj == 0) { e0 = of0[4 * i + j]; e1 = of0[8 + 4 * i + j]; }
          else if (jj == 1) { e0 = of1[4 * i + j]; e1 = of1[8 + 4 * i + j]; }
          else if (jj == 2) { e0 = of2[4 * i + j]; e1 = of2[8 + 4 * i + j]; }
          else { e0 = of3[4 * i + j]; e1 = of3[8 + 4 * i + j]; }
          w0[j] = empty ? 0.0f : e0;
          w1[j] = empty ? 0.0f : e1;
        }
        *(device float4*)(o + 32 * jj)     = w0;
        *(device float4*)(o + 32 * jj + 4) = w1;
      }
    }
#else
    UNROLL for (short i = 0; i < 2; ++i) {
      if (i == 1 && !r1_ok) {
        continue;
      }
      const float rr = 1.0f / sum_s[i];
      device bfloat* o = (device bfloat*)out + ((size_t(bb) * q_shape[1] + (i == 0 ? h0 : h1)) * qL + (i == 0 ? t0 : t1)) * D + dh * 128 + fcol;
      UNROLL for (short jj = 0; jj < TDH / 2; ++jj) {
        vec<bfloat, 8> w;
        UNROLL for (short j = 0; j < 4; ++j) {
          float e0, e1;
          if (jj == 0) {
            e0 = of0[4 * i + j];
            e1 = of0[8 + 4 * i + j];
          } else if (jj == 1) {
            e0 = of1[4 * i + j];
            e1 = of1[8 + 4 * i + j];
          } else if (jj == 2) {
            e0 = of2[4 * i + j];
            e1 = of2[8 + 4 * i + j];
          } else {
            e0 = of3[4 * i + j];
            e1 = of3[8 + 4 * i + j];
          }
          w[j] = bfloat(e0 * rr);
          w[4 + j] = bfloat(e1 * rr);
        }
        *(device vec<bfloat, 8>*)(o + 32 * jj) = w;
      }
    }
#endif
