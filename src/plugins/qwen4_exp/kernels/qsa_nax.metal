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

    const int tq = int(threadgroup_position_in_grid.x);
    const int kvh = int(threadgroup_position_in_grid.y);
    const ushort dh = simdgroup_index_in_threadgroup;
    const ushort lane = thread_index_in_simdgroup;
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;

    const int qL = q_shape[2];
#ifdef QSA_NAX_PAGED
    const int spilled_b = lut_shape[0];
    const int tail_len = tail_k_shape[2];
    const int kL = spilled_b * 4 + tail_len;
#else
    const int kL = k_shape[2];
#endif
#ifdef QSA_NAX_SPLIT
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
    const uint skl = uint(k_strides[2]), svl = uint(v_strides[2]);
    const short fcol = 2 * fn;
    const device bfloat* kb = (const device bfloat*)k + bb * k_strides[0] + kvh * k_strides[1] + dh * 128 + fcol;
    const device bfloat* vb = (const device bfloat*)v + bb * v_strides[0] + kvh * v_strides[1] + dh * 128 + fcol;
#ifdef QSA_NAX_PAGED
    const uint stkl = uint(tail_k_strides[2]), stvl = uint(tail_v_strides[2]);
    const device bfloat* tkb = (const device bfloat*)tail_k + bb * tail_k_strides[0] + kvh * tail_k_strides[1] + dh * 128 + fcol;
    const device bfloat* tvb = (const device bfloat*)tail_v + bb * tail_v_strides[0] + kvh * tail_v_strides[1] + dh * 128 + fcol;
#endif
    const device bfloat* qp0 = (const device bfloat*)q + bb * q_strides[0] + h0 * sqh + t0 * sql + dh * 128 + fcol;
    const device bfloat* qp1 = (const device bfloat*)q + bb * q_strides[0] + h1 * sqh + t1 * sql + dh * 128 + fcol;
    const device int* blk = blocks + bb * blocks_strides[0] + t0 * blocks_strides[1];

    // Blocks to walk: the selection then the tail; paired, the ascending union of both rows' lists (each list
    // the selection then the tail), an entry the block | row 0's visible tokens << 24 | row 1's << 27.
    int U = nsel + (ntail > 0 ? 1 : 0);
    if (PAIR) {
      const int tid = dh * 32 + lane;
      const device int* blk1 = blk + blocks_strides[1];
      const int c1 = (p + 2) >> 2;
      const int nsel1 = has1 ? min(TOPK, c1) : 0;
      const int ntail1 = has1 ? p + 2 - (c1 << 2) : 0;
      const int LA = U;
      const int LB = nsel1 + (ntail1 > 0 ? 1 : 0);
      auto ea = [&](int i) -> int { return i < nsel ? blk[i] : complete; };
      auto eb = [&](int j) -> int { return j < nsel1 ? blk1[j] : c1; };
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
      // dpre[j]: row 1's entries before j that row 0 also lists (a run of RUN entries a thread).
      constexpr int RUN = (TOPK + 1 + 63) / 64;
      const int j0 = tid * RUN;
      uint dup = 0;
      int c = 0;
      for (int r = 0; r < RUN && j0 + r < LB; ++r) {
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
      for (int r = 0; r < RUN && j0 + r < LB; ++r) {
        dpre[j0 + r] = ushort(pre);
        pre += (dup >> r) & 1;
      }
      if (tid == 0) dpre[LB] = ushort(dups);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int i = tid; i < LA; i += 64) {
        const int x = ea(i);
        const int l = lowB(x);
        const bool both = l < LB && eb(l) == x;
        const uint n0 = i < nsel ? 4 : ntail;
        const uint n1 = both ? (l < nsel1 ? 4 : ntail1) : 0;
        uni[i + l - dpre[l]] = uint(x) | n0 << 24 | n1 << 27;
      }
      for (int j = tid; j < LB; j += 64) {
        const int x = eb(j);
        const int l = lowA(x);
        if (l < LA && ea(l) == x) continue;
        uni[j - dpre[j] + l] = uint(x) | uint(j < nsel1 ? 4 : ntail1) << 27;
      }
      U = LA + LB - dups;
      threadgroup_barrier(mem_flags::mem_threadgroup);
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
    auto blk_at = [&](int u) -> int { return PAIR ? int(uni[u] & 0xFFFFFFu) : (u < nsel ? blk[u] : complete); };
    int nrow_b[4];
    int ncol_n[2][2];  // [fragment][row half]
    auto fetch = [&](int u0) {
#ifdef QSA_NAX_PAGED
      if (!PAIR) {
        // 8-lane cooperative block+LUT lookup via simd_shuffle: 24x fewer global blk[]/lut[]
        // loads per step (8 instead of 192 per simdgroup), zero barriers, zero TGEM.
        // Bit 31 (e < 0): cold/OOB; Bit 30 (0x40000000): tail; Bits 29..0: slab slot / tail blk.
        int my_enc = int(0x80000000u);
        if (lane < 8) {
          const int u = u0 + lane;
          if (u < U) {
            const int b = blk_at(u);
            if (b >= 0 && b < spilled_b) {
              const int sl = lut[b];
              my_enc = sl >= 0 ? sl : int(0x80000000u);
            } else if (b >= spilled_b) {
              my_enc = (b - spilled_b) | 0x40000000;
            }
          }
        }
        UNROLL for (short r = 0; r < 4; ++r) {
          const ushort idx = ushort((16 * (r >> 1) + fm + 8 * (r & 1)) >> 2);
          const int e = simd_shuffle(my_enc, idx);
          nrow_b[r] = (e < 0) ? 0 : e;
        }
        UNROLL for (short f = 0; f < 2; ++f) {
          const ushort idx = ushort(4 * f + (fn >> 2));
          const int u = u0 + int(idx);
          int vis = u < nsel ? 4 : (u < U ? ntail : 0);
          if (HAS_COLD && vis > 0) {
            if (simd_shuffle(my_enc, idx) < 0) vis = 0;
          }
          ncol_n[f][0] = vis;
          ncol_n[f][1] = vis;
        }
        return;
      }
#endif
      UNROLL for (short r = 0; r < 4; ++r) {
        const int u = u0 + ((16 * (r >> 1) + fm + 8 * (r & 1)) >> 2);
#ifdef QSA_NAX_PAGED
        int enc = 0;
        if (u < U) {
          const int b = blk_at(u);
          if (b >= 0 && b < spilled_b) {
            const int sl = lut[b];
            enc = sl >= 0 ? sl : 0;
          } else if (b >= spilled_b) {
            enc = (b - spilled_b) | 0x40000000;
          }
        }
        nrow_b[r] = enc;
#else
        nrow_b[r] = u < U ? blk_at(u) : 0;
#endif
      }
      UNROLL for (short f = 0; f < 2; ++f) {
        const int u = u0 + 4 * f + (fn >> 2);
        if (PAIR) {
          const uint e = u < U ? uni[u] : 0u;
          int v0 = int((e >> 24) & 7u);
          int v1 = int((e >> 27) & 7u);
#ifdef QSA_NAX_PAGED
          if (HAS_COLD && (v0 > 0 || v1 > 0)) {
            const int b_col = int(e & 0xFFFFFFu);
            if (b_col < spilled_b && lut[b_col] < 0) {
              v0 = 0;
              v1 = 0;
            }
          }
#endif
          ncol_n[f][0] = v0;
          ncol_n[f][1] = v1;
        } else {
#ifdef QSA_NAX_PAGED
          int vis = u < nsel ? 4 : (u < U ? ntail : 0);
          if (HAS_COLD && vis > 0) {
            const int b_col = blk_at(u);
            if (b_col < 0 || (b_col < spilled_b && lut[b_col] < 0)) vis = 0;
          }
          ncol_n[f][0] = vis;
          ncol_n[f][1] = vis;
#else
          ncol_n[f][0] = u < nsel ? 4 : (u < U ? ntail : 0);
          ncol_n[f][1] = ncol_n[f][0];
#endif
        }
      }
    };
#ifdef QSA_NAX_SPLIT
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
      uint krow[4];
#ifdef QSA_NAX_PAGED
      bool any_tail_lane = false;
      UNROLL for (short r = 0; r < 4; ++r) {
        const int enc = nrow_b[r];
        if ((enc & 0x40000000) != 0) {
          any_tail_lane = true;
          krow[r] = uint(min(((enc & 0x3FFFFFFF) * 4) + (fm & 3), tail_len - 1)) | 0x80000000u;
        } else {
          krow[r] = uint(enc * 4 + (fm & 3));
        }
      }
      const bool any_tail = simd_any(any_tail_lane);
#else
      UNROLL for (short r = 0; r < 4; ++r) {
        krow[r] = uint(min(nrow_b[r] * 4 + (fm & 3), kL - 1));
      }
#endif
      int nvis[2][2];
      UNROLL for (short f = 0; f < 2; ++f) {
        nvis[f][0] = ncol_n[f][0];
        nvis[f][1] = ncol_n[f][1];
      }
#ifdef QSA_NAX_SPLIT
      if (step + 1 < s_hi) {
#else
      if (step + 1 < nsteps) {
#endif
        fetch((step + 1) * SB);
      }
#ifdef QSA_NAX_PAGED
      // Both simdgroups observe identical `nvis`, so skipping an all-cold step is threadgroup-uniform.
      if (HAS_COLD && !simd_any(nvis[0][0] != 0 || nvis[1][0] != 0 || nvis[0][1] != 0 || nvis[1][1] != 0)) {
        continue;
      }
#endif

      // S = Q K^T over this half of D: one 16x32x32 op per 32 head dims.
      auto s_ct = qk_op.template get_destination_cooperative_tensor<qa_t, kb_t, float>();
      UNROLL for (short i = 0; i < 16; ++i) {
        s_ct[i] = 0.0f;
      }
      UNROLL for (short jj = 0; jj < TDH / 2; ++jj) {
        const vec<bfloat, 8> qa = *(const device vec<bfloat, 8>*)(qp0 + 32 * jj);
        const vec<bfloat, 8> qb = r1_ok ? *(const device vec<bfloat, 8>*)(qp1 + 32 * jj) : vec<bfloat, 8>(0);
        vec<bfloat, 8> a0, a1, a2, a3;
#ifdef QSA_NAX_PAGED
        if (!any_tail) {
          a0 = *(const device vec<bfloat, 8>*)(kb + (krow[0] * skl + 32 * jj));
          a1 = *(const device vec<bfloat, 8>*)(kb + (krow[1] * skl + 32 * jj));
          a2 = *(const device vec<bfloat, 8>*)(kb + (krow[2] * skl + 32 * jj));
          a3 = *(const device vec<bfloat, 8>*)(kb + (krow[3] * skl + 32 * jj));
        } else {
          a0 = *(const device vec<bfloat, 8>*)(((krow[0] & 0x80000000u) != 0u ? tkb + (krow[0] & 0x7FFFFFFFu) * stkl : kb + krow[0] * skl) + 32 * jj);
          a1 = *(const device vec<bfloat, 8>*)(((krow[1] & 0x80000000u) != 0u ? tkb + (krow[1] & 0x7FFFFFFFu) * stkl : kb + krow[1] * skl) + 32 * jj);
          a2 = *(const device vec<bfloat, 8>*)(((krow[2] & 0x80000000u) != 0u ? tkb + (krow[2] & 0x7FFFFFFFu) * stkl : kb + krow[2] * skl) + 32 * jj);
          a3 = *(const device vec<bfloat, 8>*)(((krow[3] & 0x80000000u) != 0u ? tkb + (krow[3] & 0x7FFFFFFFu) * stkl : kb + krow[3] * skl) + 32 * jj);
        }
#else
        a0 = *(const device vec<bfloat, 8>*)(kb + (krow[0] * skl + 32 * jj));
        a1 = *(const device vec<bfloat, 8>*)(kb + (krow[1] * skl + 32 * jj));
        a2 = *(const device vec<bfloat, 8>*)(kb + (krow[2] * skl + 32 * jj));
        a3 = *(const device vec<bfloat, 8>*)(kb + (krow[3] * skl + 32 * jj));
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
#ifdef QSA_NAX_PAGED
        if (HAS_COLD || PAIR) {
          const bool row_valid = (new_max > -FLT_MAX * 0.5f);
          UNROLL for (short f = 0; f < 2; ++f) {
            UNROLL for (short j = 0; j < 4; ++j) {
              s[f][4 * i + j] = row_valid ? fast::exp2(s[f][4 * i + j] - new_max) : 0.0f;
              rs += s[f][4 * i + j];
            }
          }
          rs += simd_shuffle_xor(rs, ushort(1));
          rs += simd_shuffle_xor(rs, ushort(8));
          factor[i] = (max_s[i] > -FLT_MAX * 0.5f) ? fast::exp2(max_s[i] - new_max) : 0.0f;
        } else {
          UNROLL for (short f = 0; f < 2; ++f) {
            UNROLL for (short j = 0; j < 4; ++j) {
              s[f][4 * i + j] = fast::exp2(s[f][4 * i + j] - new_max);
              rs += s[f][4 * i + j];
            }
          }
          rs += simd_shuffle_xor(rs, ushort(1));
          rs += simd_shuffle_xor(rs, ushort(8));
          factor[i] = fast::exp2(max_s[i] - new_max);
        }
#else
        UNROLL for (short f = 0; f < 2; ++f) {
          UNROLL for (short j = 0; j < 4; ++j) {
            s[f][4 * i + j] = fast::exp2(s[f][4 * i + j] - new_max);
            rs += s[f][4 * i + j];
          }
        }
        rs += simd_shuffle_xor(rs, ushort(1));
        rs += simd_shuffle_xor(rs, ushort(8));
        factor[i] = fast::exp2(max_s[i] - new_max);
#endif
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
        UNROLL for (short id = 0; id < TDH; id += 2) {
          vec<bfloat, 8> ra, rb;
#ifdef QSA_NAX_PAGED
          if (!any_tail) {
            ra = *(const device vec<bfloat, 8>*)(vb + (krow[2 * f] * svl + 16 * id));
            rb = *(const device vec<bfloat, 8>*)(vb + (krow[2 * f + 1] * svl + 16 * id));
          } else {
            ra = *(const device vec<bfloat, 8>*)(((krow[2 * f] & 0x80000000u) != 0u ? tvb + (krow[2 * f] & 0x7FFFFFFFu) * stvl : vb + krow[2 * f] * svl) + 16 * id);
            rb = *(const device vec<bfloat, 8>*)(((krow[2 * f + 1] & 0x80000000u) != 0u ? tvb + (krow[2 * f + 1] & 0x7FFFFFFFu) * stvl : vb + krow[2 * f + 1] * svl) + 16 * id);
          }
#else
          ra = *(const device vec<bfloat, 8>*)(vb + (krow[2 * f] * svl + 16 * id));
          rb = *(const device vec<bfloat, 8>*)(vb + (krow[2 * f + 1] * svl + 16 * id));
#endif
          UNROLL for (short j = 0; j < 4; ++j) {
            vb_ct[j] = ra[j];
            vb_ct[4 + j] = rb[j];
            vb_ct[8 + j] = ra[4 + j];
            vb_ct[12 + j] = rb[4 + j];
            if (PV_K == 32) {
              vb_ct[16 + j] = ra[j];
              vb_ct[20 + j] = rb[j];
              vb_ct[24 + j] = ra[4 + j];
              vb_ct[28 + j] = rb[4 + j];
            }
          }
          UNROLL for (short tt = 0; tt < PV_TERMS; tt += PV_K / 16) {
            UNROLL for (short i = 0; i < 8; ++i) {
              pa_ct[i] = pc[tt][i];
              if (PV_K == 32) {
                pa_ct[8 + i] = pc[tt + 1][i];
              }
            }
            if (id == 0) {
              pv_op.run(pa_ct, vb_ct, of0);
            } else if (id == 2) {
              pv_op.run(pa_ct, vb_ct, of1);
            } else if (id == 4) {
              pv_op.run(pa_ct, vb_ct, of2);
            } else {
              pv_op.run(pa_ct, vb_ct, of3);
            }
          }
        }
      }
    }

#ifdef QSA_NAX_SPLIT
    const bool empty = (s_lo >= s_hi);
    UNROLL for (short i = 0; i < 2; ++i) {
      if (i == 1 && !r1_ok) {
        continue;
      }
      const size_t pidx = ((size_t(bb) * q_shape[1] + size_t(i == 0 ? h0 : h1)) * size_t(qL) + size_t(i == 0 ? t0 : t1)) * size_t(NSPLIT) + size_t(jsp);
      device float* o = pacc + pidx * D + dh * 128 + fcol;
#ifdef QSA_NAX_PAGED
      const bool row_empty = empty || ((HAS_COLD || PAIR) && max_s[i] <= -FLT_MAX * 0.5f);
#else
      const bool row_empty = empty;
#endif
      if (dh == 0 && fn == 0) {
        pml[pidx * 2]     = row_empty ? -INFINITY : max_s[i];
        pml[pidx * 2 + 1] = row_empty ? 0.0f      : sum_s[i];
      }
      UNROLL for (short jj = 0; jj < TDH / 2; ++jj) {
        float4 w0, w1;
        UNROLL for (short j = 0; j < 4; ++j) {
          float e0, e1;
          if (jj == 0) { e0 = of0[4 * i + j]; e1 = of0[8 + 4 * i + j]; }
          else if (jj == 1) { e0 = of1[4 * i + j]; e1 = of1[8 + 4 * i + j]; }
          else if (jj == 2) { e0 = of2[4 * i + j]; e1 = of2[8 + 4 * i + j]; }
          else { e0 = of3[4 * i + j]; e1 = of3[8 + 4 * i + j]; }
          w0[j] = row_empty ? 0.0f : e0;
          w1[j] = row_empty ? 0.0f : e1;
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
