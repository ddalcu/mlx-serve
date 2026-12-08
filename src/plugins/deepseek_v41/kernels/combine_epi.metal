    // The MoE combine in the shared down GEMM (prompt/gate_gemm.zig `launchCombine`, appended to gate_gemm_nt.metal's body): the
    // prompt MoE's combine in the shared expert's down projection. Every simdgroup has stored its outputs in y as MLX
    // stores them (bf16). Each output then takes moe_combine.metal's statement, its TOPK routed rows (dn at the rows
    // `inv` names, in slot order) summed in fp32 from zero, plus the stored shared value widened back, rounded once.
    // The barrier makes the stores visible, so a thread can take a row's consecutive columns whichever simdgroup
    // stored them (the gathers of dn then read whole rows).
    threadgroup_barrier(mem_flags::mem_device);
    {
      const int e_rows = min(int(BM), M - c_row);
      const int e_cols = min(int(BN), N - c_col);
      device T* Y = y + c_row_long * size_t(ldd) + c_col_long;
      for (int e = int(thread_index_in_threadgroup); e < int(BM) * int(BN); e += int(WM) * int(WN) * 32) {
        const int r = e / int(BN);
        const int c = e % int(BN);
        if (r < e_rows && c < e_cols) {
          const size_t row = c_row_long + size_t(r);
          float acc = 0.0f;
          for (int j = 0; j < TOPK; ++j) acc += float(dn[size_t(inv[row * size_t(TOPK) + size_t(j)]) * size_t(N) + c_col_long + size_t(c)]);
          device T* o = Y + size_t(r) * size_t(ldd) + size_t(c);
          *o = T(acc + float(*o));
        }
      }
    }
