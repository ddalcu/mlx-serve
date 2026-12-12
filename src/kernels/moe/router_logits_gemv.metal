// Folded router-logits GEMV, bit-for-bit against the Matmul dispatch it removes.
// A dense bf16 weight is stored [in, out] and at M = 1 matmul.cpp sends
// `x [K] @ w [K, N]` to `gemv_t` with bm4/bn2/sm8/sn4/tm4/tn4 whenever
// 4 <= N < 1024 and K >= 256: a 256-thread group covering 32 output columns,
// each lane holding a (thrM, thrN) tile of 4 K-rows x 4 columns per 128-row
// block, f32 sequential accumulate, a strides-SN*sm butterfly over thrM, then a
// threadgroup exchange across the four sgM subgroups.
//
// gemv_t fans the columns over one threadgroup per 32; this fold does the same:
// the kernel launches SLICES threadgroups per row (z index `slice`), each doing
// one c0 = slice * 32 block (strided over 256 for wider N). That TG/32
// simdgroups take ceil(8/NSG) of gemv_t's eight roles each — only the mapping
// of lanes to work changes; every add lands in the same order on the same f32
// partials, and the store rounds to TOUT exactly where `out_vec` did.
//
// Each slice writes its columns to the `rlg` scratch (the bits a Matmul would
// have emitted), then one thread arrives on the row's `fctr` counter. The last
// arriver falls through to the selection phase; the rest exit. The counter is
// a fresh host-zeroed buffer per dispatch (the glm5 hc_pre shape): exactly
// SLICES arrivals land on a zeroed cell, so `old == SLICES - 1` marks the last
// arriver, and an aborted command buffer cannot strand a count that flips a
// later call.
{
  const uint slice = thread_position_in_grid.z;
  const uint sg = tid >> 5;
  const uint thrM = lane >> 2;
  const uint thrN = lane & 3u;
  for (uint c0 = slice * 32; c0 < (uint)NE; c0 += 256) {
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
        const size_t rxb = (size_t)row * (size_t)FH;
        int bm = bm0;
        for (int i = 0; i < FH / 128; ++i) {
          float v_coeff[4];
          for (int tm = 0; tm < 4; ++tm) v_coeff[tm] = float(rx[rxb + bm + tm]);
          for (int tm = 0; tm < 4; ++tm) {
            bfloat16_t inter[4];
            for (int tn = 0; tn < 4; ++tn) inter[tn] = rw[(size_t)(bm + tm) * NE + out_col + tn];
            for (int tn = 0; tn < 4; ++tn) result[tn] += v_coeff[tm] * inter[tn];
          }
          bm += 128;
        }
        if (FH % 128 != 0) {
          for (int tm = 0; tm < 4 && bm + tm < FH; ++tm) {
            const float vc = float(rx[rxb + bm + tm]);
            bfloat16_t inter[4];
            for (int tn = 0; tn < 4; ++tn) inter[tn] = rw[(size_t)(bm + tm) * NE + out_col + tn];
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
          device metal::atomic_uint* arlg =
              reinterpret_cast<device metal::atomic_uint*>(rlg);
          for (int tn = 0; tn < 4; tn += 2) {
            const uint pw = as_type<uint>(ushort2(
                as_type<ushort>(bfloat16_t(result[tn])),
                as_type<ushort>(bfloat16_t(result[tn + 1]))));
            metal::atomic_store_explicit(
                &arlg[(rbase + out_col + tn) >> 1], pw,
                metal::memory_order_relaxed);
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // Arrival (the hc_pre_body pattern): the rlg stores above are relaxed
  // atomics, so they already sit at the L2 point of coherence; the seq_cst
  // device fence orders them before tid0's arrive-add, and the last
  // arriver falls through while the rest exit. The counter is a fresh
  // host-zeroed buffer per dispatch: exactly SLICES increments land on a
  // zeroed cell, so old == SLICES - 1 marks the last arriver; its
  // trailing fence plus atomic loads acquire the siblings' rlg stores
  // for the reload.
  metal::atomic_thread_fence(mem_flags::mem_device,
      metal::memory_order_seq_cst, metal::thread_scope_device);
  threadgroup_barrier(mem_flags::mem_device);
  if (tid == 0) {
    device metal::atomic_uint* actr =
        reinterpret_cast<device metal::atomic_uint*>(
            const_cast<device uint*>(fctr));
    const uint old = metal::atomic_fetch_add_explicit(
        &actr[row], 1u, metal::memory_order_relaxed);
    ffin = (old == 7u) ? 1u : 0u; // ROUTER_FOLD_SLICES - 1
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (ffin == 0u) return;
  metal::atomic_thread_fence(mem_flags::mem_device,
      metal::memory_order_seq_cst, metal::thread_scope_device);
}
