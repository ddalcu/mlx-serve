constexpr uint NSG = (uint)NSGVAL;
constexpr uint TGN = NSG * 32u;
constexpr uint SLAB = (uint)SLABVAL;
constexpr uint TSTRIDE = (uint)TSTRIDEVAL;
static_assert(SLAB == 64u);
static_assert((SLAB * 32u) % TGN == 0);
constexpr uint USEH4 = (uint)USEH4VAL;
constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, 16, false, false, true,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
threadgroup bfloat tile[128*TSTRIDE];
const uint nb   = (uint)POOL_shape[1];
const uint rows = (uint)Q_shape[2];
const uint tid  = thread_position_in_threadgroup.x;
const uint sg   = tid / 32u;
const uint lane = tid % 32u;
const uint rg   = threadgroup_position_in_grid.y;
const uint gsh  = threadgroup_position_in_grid.x;
const uint NSH  = (uint)threadgroups_per_grid.x;
const short qid = lane >> 2;
const short fm  = ((qid & 4) | ((lane >> 1) & 3));
const short fn  = ((qid & 2) | (lane & 1)) * 4;
const uint nslab = (nb + SLAB - 1u) / SLAB;
auto ct_a  = op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
auto ct_b0 = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
auto ct_b1 = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
auto ct_c0 = op.get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(ct_a)>,
    metal::remove_addrspace_t<decltype(ct_b0)>, float>();
auto ct_c1 = op.get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(ct_a)>,
    metal::remove_addrspace_t<decltype(ct_b1)>, float>();
if (USEH4 != 0u) {
  const uint qrow0 = rg * (NSG*16u) + sg * 16u;
  bfloat A[4][8][8];
  #pragma unroll
  for (short h = 0; h < 4; h++) {
    #pragma unroll
    for (short ks = 0; ks < 8; ks++) {
      #pragma unroll
      for (short i = 0; i < 2; i++) {
        #pragma unroll
        for (short j = 0; j < 4; j++) {
          const uint qr = qrow0 + (uint)(fm + i*8), c = (uint)ks*16u + (uint)(fn + j);
          A[h][ks][i*4+j] = (qr < rows) ? Q[((ulong)h*(ulong)rows + qr)*128ul + c] : (bfloat)0;
        }
      }
    }
  }
  float acc0[16], acc1[16];
  for (uint sl = gsh; sl < nslab; sl += NSH) {
    const uint n0 = sl * SLAB;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint i = 0; i < (SLAB * 32u)/TGN; i++) {
      const uint vidx = tid + i*TGN;
      const uint n = vidx >> 5;
      const uint k4 = (vidx & 31u) << 2;
      const bfloat4 v = ((n0 + n) < nb) ? *(const device bfloat4*)(POOL + (ulong)(n0 + n)*128ul + k4) : bfloat4(0);
      tile[(k4 + 0u)*TSTRIDE + n] = v.x;
      tile[(k4 + 1u)*TSTRIDE + n] = v.y;
      tile[(k4 + 2u)*TSTRIDE + n] = v.z;
      tile[(k4 + 3u)*TSTRIDE + n] = v.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (short e = 0; e < 16; e++) { acc0[e] = 0.0f; acc1[e] = 0.0f; }
    #pragma unroll
    for (short h = 0; h < 4; h++) {
      #pragma unroll
      for (short e = 0; e < 16; e++) { ct_c0[e] = 0.0f; ct_c1[e] = 0.0f; }
      #pragma unroll
      for (short ks = 0; ks < 8; ks++) {
        #pragma unroll
        for (short i = 0; i < 8; i++) ct_a[i] = A[h][ks][i];
        #pragma unroll
        for (short i = 0; i < 2; i++) {
          #pragma unroll
          for (short j = 0; j < 4; j++) {
            const uint kk = (uint)ks*16u + (uint)(fm + i*8);
            const uint col = (uint)(fn + j);
            ct_b0[i*4+j]     = tile[kk*TSTRIDE + col];
            ct_b0[8 + i*4+j] = tile[kk*TSTRIDE + col + 16u];
            ct_b1[i*4+j]     = tile[kk*TSTRIDE + col + 32u];
            ct_b1[8 + i*4+j] = tile[kk*TSTRIDE + col + 48u];
          }
        }
        op.run(ct_a, ct_b0, ct_c0);
        op.run(ct_a, ct_b1, ct_c1);
      }
      #pragma unroll
      for (short e = 0; e < 16; e++) {
        acc0[e] += metal::max(ct_c0[e], 0.0f);
        acc1[e] += metal::max(ct_c1[e], 0.0f);
      }
    }
    if (n0 + SLAB <= nb && (nb & 3u) == 0u) {
      #pragma unroll
      for (short i = 0; i < 2; i++) {
        const uint qr = qrow0 + (uint)(fm + i*8);
        if (qr < rows) {
          const ulong row_base = (ulong)qr*(ulong)nb + n0 + (uint)fn;
          *(device float4*)(OUT + row_base)        = float4(acc0[i*4+0], acc0[i*4+1], acc0[i*4+2], acc0[i*4+3]);
          *(device float4*)(OUT + row_base + 16ul) = float4(acc0[8+i*4+0], acc0[8+i*4+1], acc0[8+i*4+2], acc0[8+i*4+3]);
          *(device float4*)(OUT + row_base + 32ul) = float4(acc1[i*4+0], acc1[i*4+1], acc1[i*4+2], acc1[i*4+3]);
          *(device float4*)(OUT + row_base + 48ul) = float4(acc1[8+i*4+0], acc1[8+i*4+1], acc1[8+i*4+2], acc1[8+i*4+3]);
        }
      }
    } else {
      #pragma unroll
      for (short i = 0; i < 2; i++) {
        #pragma unroll
        for (short j = 0; j < 4; j++) {
          const uint qr = qrow0 + (uint)(fm + i*8);
          const uint c0 = n0 + (uint)(fn + j), c1 = c0 + 16u, c2 = c0 + 32u, c3 = c0 + 48u;
          if (qr < rows) {
            if (c0 < nb) OUT[(ulong)qr*(ulong)nb + c0] = acc0[i*4+j];
            if (c1 < nb) OUT[(ulong)qr*(ulong)nb + c1] = acc0[8 + i*4+j];
            if (c2 < nb) OUT[(ulong)qr*(ulong)nb + c2] = acc1[i*4+j];
            if (c3 < nb) OUT[(ulong)qr*(ulong)nb + c3] = acc1[8 + i*4+j];
          }
        }
      }
    }
  }
} else {
  const uint arow0 = rg * (NSG*16u) + sg * 16u;
  const uint qrow0 = arow0 / 4u;
  bfloat a0[8],a1[8],a2[8],a3[8],a4[8],a5[8],a6[8],a7[8];
  #define LOADA(KS, DST) { _Pragma("unroll") for (short i = 0; i < 2; i++) { _Pragma("unroll") for (short j = 0; j < 4; j++) { const uint ar = arow0 + fm + i*8, c = (KS)*16u + fn + j; const uint qr = ar >> 2, hh = ar & 3u; DST[i*4+j] = (qr < rows) ? Q[((ulong)hh*(ulong)rows + qr)*128ul + c] : (bfloat)0; } } }
  LOADA(0u,a0) LOADA(1u,a1) LOADA(2u,a2) LOADA(3u,a3)
  LOADA(4u,a4) LOADA(5u,a5) LOADA(6u,a6) LOADA(7u,a7)
  for (uint sl = gsh; sl < nslab; sl += NSH) {
    const uint n0 = sl * SLAB;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint i = 0; i < (SLAB * 32u)/TGN; i++) {
      const uint vidx = tid + i*TGN;
      const uint n = vidx >> 5;
      const uint k4 = (vidx & 31u) << 2;
      const bfloat4 v = ((n0 + n) < nb) ? *(const device bfloat4*)(POOL + (ulong)(n0 + n)*128ul + k4) : bfloat4(0);
      tile[(k4 + 0u)*TSTRIDE + n] = v.x;
      tile[(k4 + 1u)*TSTRIDE + n] = v.y;
      tile[(k4 + 2u)*TSTRIDE + n] = v.z;
      tile[(k4 + 3u)*TSTRIDE + n] = v.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (short i = 0; i < 16; i++) { ct_c0[i] = 0.0f; ct_c1[i] = 0.0f; }
    #define STEP(KS, SRCA) { _Pragma("unroll") for (short i = 0; i < 8; i++) ct_a[i] = SRCA[i]; _Pragma("unroll") for (short i = 0; i < 2; i++) { _Pragma("unroll") for (short j = 0; j < 4; j++) { const uint kk = (KS)*16u + fm + i*8; const uint col = fn + j; ct_b0[i*4+j] = tile[kk*TSTRIDE + col]; ct_b0[8 + i*4+j] = tile[kk*TSTRIDE + col + 16u]; ct_b1[i*4+j] = tile[kk*TSTRIDE + col + 32u]; ct_b1[8 + i*4+j] = tile[kk*TSTRIDE + col + 48u]; } } op.run(ct_a, ct_b0, ct_c0); op.run(ct_a, ct_b1, ct_c1); }
    STEP(0u,a0) STEP(1u,a1) STEP(2u,a2) STEP(3u,a3) STEP(4u,a4) STEP(5u,a5) STEP(6u,a6) STEP(7u,a7)
    float sv0[16], sv1[16];
    #pragma unroll
    for (short e = 0; e < 16; e++) {
      float v0 = metal::max(ct_c0[e], 0.0f);
      v0 += metal::max(simd_shuffle_xor(ct_c0[e], 2u), 0.0f);
      v0 += metal::max(simd_shuffle_xor(ct_c0[e], 4u), 0.0f);
      v0 += metal::max(simd_shuffle_xor(ct_c0[e], 6u), 0.0f);
      sv0[e] = v0;
      float v1 = metal::max(ct_c1[e], 0.0f);
      v1 += metal::max(simd_shuffle_xor(ct_c1[e], 2u), 0.0f);
      v1 += metal::max(simd_shuffle_xor(ct_c1[e], 4u), 0.0f);
      v1 += metal::max(simd_shuffle_xor(ct_c1[e], 6u), 0.0f);
      sv1[e] = v1;
    }
    if ((fm & 3) == 0) {
      if (n0 + SLAB <= nb && (nb & 3u) == 0u) {
        #pragma unroll
        for (short i = 0; i < 2; i++) {
          const uint qr = qrow0 + (uint)(fm + i*8) / 4u;
          if (qr < rows) {
            const ulong row_base = (ulong)qr*(ulong)nb + n0 + (uint)fn;
            *(device float4*)(OUT + row_base)        = float4(sv0[i*4+0], sv0[i*4+1], sv0[i*4+2], sv0[i*4+3]);
            *(device float4*)(OUT + row_base + 16ul) = float4(sv0[8+i*4+0], sv0[8+i*4+1], sv0[8+i*4+2], sv0[8+i*4+3]);
            *(device float4*)(OUT + row_base + 32ul) = float4(sv1[i*4+0], sv1[i*4+1], sv1[i*4+2], sv1[i*4+3]);
            *(device float4*)(OUT + row_base + 48ul) = float4(sv1[8+i*4+0], sv1[8+i*4+1], sv1[8+i*4+2], sv1[8+i*4+3]);
          }
        }
      } else {
        #pragma unroll
        for (short i = 0; i < 2; i++) {
          #pragma unroll
          for (short j = 0; j < 4; j++) {
            const uint qr = qrow0 + (uint)(fm + i*8) / 4u;
            const uint c0 = n0 + fn + j, c1 = c0 + 16u, c2 = c0 + 32u, c3 = c0 + 48u;
            if (qr < rows) {
              if (c0 < nb) OUT[(ulong)qr*(ulong)nb + c0] = sv0[i*4+j];
              if (c1 < nb) OUT[(ulong)qr*(ulong)nb + c1] = sv0[8 + i*4+j];
              if (c2 < nb) OUT[(ulong)qr*(ulong)nb + c2] = sv1[i*4+j];
              if (c3 < nb) OUT[(ulong)qr*(ulong)nb + c3] = sv1[8 + i*4+j];
            }
          }
        }
      }
    }
  }
}
