// gemm_bf16_cuda_header.cu: BF16 GEMM y[M,N] = x[M,K] . W[N,K]^T for sm_121a (GB10), mma.sync m16n8k16, FP32 accumulate.
// MLX passes actual row strides at eval. Padding is in elements, with 8 bf16 per aligned load.
// EPI 0 stores the projection, EPI 1 pairs gate and up fragments interleaved by 8, EPI 5 serves a single QKV head.
#pragma once
#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

namespace bf16g {

__device__ __forceinline__ unsigned smem_u32(const void *p) {
  return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16(unsigned dst, const void *src, bool pred) {
  int sz = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(sz));
}
// cp.async with an L2 cache policy (createpolicy): keeps one operand resident while the other streams.
__device__ __forceinline__ void cp_async16_hint(unsigned dst, const void *src, bool pred, unsigned long long pol) {
  int sz = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global.L2::cache_hint.L2::128B [%0], [%1], 16, %2, %3;\n" ::"r"(dst), "l"(src), "r"(sz),
               "l"(pol));
}
__device__ __forceinline__ unsigned long long policy_evict_last() {
  unsigned long long p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}
__device__ __forceinline__ unsigned long long policy_evict_first() {
  unsigned long long p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ void ldsm_x4(unsigned addr, unsigned &r0, unsigned &r1, unsigned &r2, unsigned &r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}

__device__ __forceinline__ void mma_bf16(float *c, const unsigned *a, const unsigned *b) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
               "{%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Byte offset of 16 B chunk c in 64 B row r. XOR spreads ldmatrix's eight rows over eight bank groups.
__device__ __forceinline__ unsigned swz(int r, int c) {
  return r * 64 + ((c ^ ((r >> 1) & 3)) << 4);
}

// Each tile projects one head of Q|K|V. Q and K are normalized and rotated at position row % S.
// All three outputs are contiguous [rows, heads, 128].
struct QkRope {
  const __nv_bfloat16 *qw = nullptr, *kw = nullptr;  // [128] norm weights
  const float *prm = nullptr;                          // [eps, log2(base), scale]
  const float4 *cs = nullptr;                         // [S][32] pairs of adjacent (cos, sin) values
  int S = 1, HQ = 32, HK = 8;
  __nv_bfloat16 *q = nullptr, *k = nullptr, *v = nullptr;
};

// The layout the host cannot see before eval (MLX hands a kernel its inputs' real strides): x's rows collapse into one
// row stride, both operands have a unit inner stride, row strides % 8 == 0 and 16-byte aligned starts. Every in-tree
// producer gives one; `lda` gets x's row stride. False: the caller fills its outputs with NaN (`fill_nan`).
template <typename SH, typename ST, typename WT>
__device__ __forceinline__ bool rows_ok(const void *x, const SH &shape, const ST &strides, int ndim, const void *w,
                                        const WT &w_strides, int &lda) {
  bool ok = strides[ndim - 1] == 1 && strides[ndim - 2] % 8 == 0 && w_strides[1] == 1 && w_strides[0] % 8 == 0 &&
            ((reinterpret_cast<size_t>(x) | reinterpret_cast<size_t>(w)) & 15) == 0;
  for (int i = 0; i + 2 < ndim; i++)
    if (shape[i] != 1 && strides[i] != (long long)shape[i + 1] * strides[i + 1]) ok = false;
  lda = (int)strides[ndim - 2];
  return ok;
}

// y[0..n) = NaN: a layout the kernel cannot read gives that forward visibly invalid rows, not wrong values, and not a
// device fault that would end the process's GPU context.
__device__ __forceinline__ void fill_nan(__nv_bfloat16 *y, long long n) {
  const long long step = (long long)gridDim.x * blockDim.x;
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += step)
    y[i] = __float2bfloat16(__int_as_float(0x7fc00000));
}

// BM x BN x BK CTA tile, WARPS_M x WARPS_N warps.
template <int BM, int BN, int WARPS_M, int WARPS_N, int STAGES, int GROUP_N, int EPI, int RASTER = 0>
__device__ __forceinline__ void gemm_tn(const __nv_bfloat16 *__restrict__ x, const __nv_bfloat16 *__restrict__ w,
                                        __nv_bfloat16 *__restrict__ y, int M, int N, int K, int lda, int ldw,
                                        int ldy, int tile, unsigned char *smem,
                                        const __nv_bfloat16 *__restrict__ silu = nullptr, QkRope qr = QkRope()) {
  static_assert(EPI != 5 || BN == 128, "EPI 5 needs one 128-column head per tile");
  constexpr int BK = 32, CH = BK / 8, KK = BK / 16;  // 16 B chunks per row, k16 steps per stage
  constexpr int NT = WARPS_M * WARPS_N * 32;
  constexpr int WM = BM / WARPS_M, WN = BN / WARPS_N;
  constexpr int FM = WM / 16, FN = WN / 8;
  static_assert(FN % 2 == 0, "WN must be a multiple of 16");
  constexpr int A_BYTES = BM * BK * 2, B_BYTES = BN * BK * 2, STAGE_BYTES = A_BYTES + B_BYTES;
  constexpr int A_CH = BM * CH / NT, B_CH = BN * CH / NT;  // 16 B chunks per thread per stage
  static_assert(BM * CH % NT == 0 && BN * CH % NT == 0, "chunk split");

  // Raster. RASTER 0: groups of GROUP_N column tiles, M fastest inside a group (a weight panel stays in L2 while x
  // streams). RASTER 1: groups of GROUP_N row tiles, M fastest inside a group, all N per group: a block of x rows stays
  // in L2 (loaded evict_last) while every weight tile streams through once per block (evict_first).
  const int tiles_m = (M + BM - 1) / BM, tiles_n = N / BN;
  int tm, tn;
  if (RASTER == 0) {
    int per_group = GROUP_N * tiles_m;
    int g = tile / per_group, r = tile % per_group;
    int gn = min(GROUP_N, tiles_n - g * GROUP_N);
    tm = r / gn;
    tn = g * GROUP_N + r % gn;
  } else {
    int per_group = GROUP_N * tiles_n;
    int g = tile / per_group, r = tile % per_group;
    int gm = min(GROUP_N, tiles_m - g * GROUP_N);
    tm = g * GROUP_N + r % gm;
    tn = r / gm;
  }
  const int m0 = tm * BM, n0 = tn * BN;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp / WARPS_N, wn = warp % WARPS_N;
  const unsigned sbase = smem_u32(smem);

  // Per-thread load slots (fixed across k tiles).
  const __nv_bfloat16 *a_src[A_CH];
  unsigned a_dst[A_CH];
  bool a_ok[A_CH];
#pragma unroll
  for (int i = 0; i < A_CH; i++) {
    int id = tid + i * NT, row = id / CH, ch = id % CH;
    int gr = m0 + row;
    a_ok[i] = gr < M;
    a_src[i] = x + (size_t)(a_ok[i] ? gr : 0) * lda + ch * 8;
    a_dst[i] = swz(row, ch);
  }
  const __nv_bfloat16 *b_src[B_CH];
  unsigned b_dst[B_CH];
#pragma unroll
  for (int i = 0; i < B_CH; i++) {
    int id = tid + i * NT, row = id / CH, ch = id % CH;
    b_src[i] = w + (size_t)(n0 + row) * ldw + ch * 8;
    b_dst[i] = A_BYTES + swz(row, ch);
  }

  const int KT = K / BK;
  unsigned long long pol_a = 0, pol_b = 0;
  if (RASTER == 1) {
    pol_a = policy_evict_last();
    pol_b = policy_evict_first();
  }
  auto load_stage = [&](int kt, int slot) {
    if (kt < KT) {
      unsigned s = sbase + slot * STAGE_BYTES;
      int ko = kt * BK;
      if (RASTER == 0) {
#pragma unroll
        for (int i = 0; i < A_CH; i++) cp_async16(s + a_dst[i], a_src[i] + ko, a_ok[i]);
#pragma unroll
        for (int i = 0; i < B_CH; i++) cp_async16(s + b_dst[i], b_src[i] + ko, true);
      } else {
#pragma unroll
        for (int i = 0; i < A_CH; i++) cp_async16_hint(s + a_dst[i], a_src[i] + ko, a_ok[i], pol_a);
#pragma unroll
        for (int i = 0; i < B_CH; i++) cp_async16_hint(s + b_dst[i], b_src[i] + ko, true, pol_b);
      }
    }
    cp_commit();
  };

  // ldmatrix lane addressing (row within the fragment, chunk half).
  // A (x4): lane -> row lane%16, chunk 2kk + lane/16.
  // B (x4, two n8 frags): lane -> n (lane%8) + (lane/16)*8, chunk 2kk + (lane/8)%2.
  const int a_row = wm * WM + (lane & 15), a_hi = lane >> 4;
  const int b_row = wn * WN + (lane & 7) + ((lane >> 4) << 3), b_hi = (lane >> 3) & 1;

  float acc[FM][FN][4];
#pragma unroll
  for (int i = 0; i < FM; i++)
#pragma unroll
    for (int j = 0; j < FN; j++)
#pragma unroll
      for (int q = 0; q < 4; q++) acc[i][j][q] = 0.f;

  unsigned af[2][FM][4], bfr[2][FN][2];
  auto load_frags = [&](int buf, int slot, int kk) {
    unsigned s = sbase + slot * STAGE_BYTES;
#pragma unroll
    for (int i = 0; i < FM; i++)
      ldsm_x4(s + swz(a_row + i * 16, 2 * kk + a_hi), af[buf][i][0], af[buf][i][1], af[buf][i][2], af[buf][i][3]);
#pragma unroll
    for (int j = 0; j < FN; j += 2)
      ldsm_x4(s + A_BYTES + swz(b_row + j * 8, 2 * kk + b_hi), bfr[buf][j][0], bfr[buf][j][1], bfr[buf][j + 1][0],
              bfr[buf][j + 1][1]);
  };

#pragma unroll
  for (int s = 0; s < STAGES - 1; s++) load_stage(s, s);
  cp_wait<STAGES - 2>();
  __syncthreads();
  load_frags(0, 0, 0);
  int rslot = 0, wslot = STAGES - 1;

  for (int kt = 0; kt < KT; kt++) {
#pragma unroll
    for (int kk = 0; kk < KK; kk++) {
      if (kk == KK - 1) {
        cp_wait<STAGES - 2>();
        __syncthreads();
        rslot = (rslot + 1 == STAGES) ? 0 : rslot + 1;
      }
      load_frags((kk + 1) & 1, rslot, (kk + 1) % KK);
      if (kk == 0) {
        load_stage(kt + STAGES - 1, wslot);
        wslot = (wslot + 1 == STAGES) ? 0 : wslot + 1;
      }
#pragma unroll
      for (int i = 0; i < FM; i++)
#pragma unroll
        for (int j = 0; j < FN; j++) mma_bf16(acc[i][j], af[kk & 1][i], bfr[kk & 1][j]);
    }
  }
  cp_wait<0>();

  // The extra 16 B per shared row keep the fragment writes free of bank conflicts.
  // Fragment c0,c1 at (row lane/4, cols 2*(lane%4)+{0,1}); c2,c3 at row + 8.
  __syncthreads();
  constexpr bool SWI = EPI == 1;
  constexpr int OUT_N = SWI ? BN / 2 : BN;  // output columns of this tile
  constexpr int SROW = OUT_N * 2 + 16;      // staged row pitch in bytes
  static_assert(BM * SROW <= STAGES * STAGE_BYTES, "staged tile must fit the pipeline buffers");
  const int er = lane >> 2, ec = (lane & 3) * 2;
#pragma unroll
  for (int i = 0; i < FM; i++) {
    int lrow = wm * WM + i * 16 + er;
    if (!SWI) {
#pragma unroll
      for (int j = 0; j < FN; j++) {
        int lcol = wn * WN + j * 8 + ec;
        *reinterpret_cast<__nv_bfloat162 *>(smem + lrow * SROW + lcol * 2) = __floats2bfloat162_rn(acc[i][j][0], acc[i][j][1]);
        *reinterpret_cast<__nv_bfloat162 *>(smem + (lrow + 8) * SROW + lcol * 2) =
            __floats2bfloat162_rn(acc[i][j][2], acc[i][j][3]);
      }
    } else {
#pragma unroll
      for (int j = 0; j < FN; j += 2) {
        int lcol = (wn * WN) / 2 + (j / 2) * 8 + ec;
#pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
          const int q = 2 * pair;
          const auto a = silu[__bfloat16_as_ushort(__float2bfloat16(acc[i][j][q]))];
          const auto b = silu[__bfloat16_as_ushort(__float2bfloat16(acc[i][j][q + 1]))];
          const auto up = __floats2bfloat162_rn(acc[i][j + 1][q], acc[i][j + 1][q + 1]);
          *reinterpret_cast<__nv_bfloat162 *>(smem + (lrow + 8 * pair) * SROW + lcol * 2) =
              __hmul2(__halves2bfloat162(a, b), up);
        }
      }
    }
  }
  __syncthreads();
  if (EPI == 5 && n0 < (qr.HQ + qr.HK) * 128) {
    constexpr int D = 128;
    const int hh = n0 / D;
    const int heads = hh < qr.HQ ? qr.HQ : qr.HK;
    const int head = hh < qr.HQ ? hh : hh - qr.HQ;
    __nv_bfloat16 *dst = hh < qr.HQ ? qr.q : qr.k;
    const __nv_bfloat16 *nw = hh < qr.HQ ? qr.qw : qr.kw;
    auto w32 = cooperative_groups::tiled_partition<32>(cooperative_groups::this_thread_block());
    const float eps = qr.prm[0];
    const auto *weights = reinterpret_cast<const __nv_bfloat162 *>(nw);
    const auto wa = weights[lane], wb = weights[lane + 32];
    constexpr int stride = NT / 32;
    const unsigned seq = qr.S, step = stride % seq;
    unsigned pos = (m0 + warp) % seq;
#pragma unroll 4
    for (int lrow = warp; lrow < BM && m0 + lrow < M; lrow += stride) {
      const auto *row = reinterpret_cast<const __nv_bfloat16 *>(smem + lrow * SROW);
      auto *out = dst + ((size_t)(m0 + lrow) * heads + head) * D;
      // rms_norm_small sums eight adjacent values per lane, with zeros in lanes 16..31 of the full warp.
      const uint4 raw = lane < 16 ? reinterpret_cast<const uint4 *>(row)[lane] : make_uint4(0, 0, 0, 0);
      const auto *x = reinterpret_cast<const __nv_bfloat16 *>(&raw);
      float ss = 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float v = __bfloat162float(x[j]);
        ss += v * v;
      }
      ss = cooperative_groups::reduce(w32, ss, cooperative_groups::plus<float>());
      const float inv = rsqrt(ss / static_cast<float>(D) + eps);

      // All lanes own two RoPE pairs. Reading both halves from the tile avoids a shuffle for every value.
      auto norm = [&](int i, __nv_bfloat162 weight) {
        const float2 x = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162 *>(row)[i]);
        const auto y = __floats2bfloat162_rn(x.x * inv, x.y * inv);
        return __bfloat1622float2(__hmul2(y, weight));
      };
      const float2 a = norm(lane, wa), b = norm(lane + 32, wb);
      const float4 cs = qr.cs[pos * 32 + lane];
      // MLX's rope_impl rounds the second input's product first in both outputs.
      auto *pairs = reinterpret_cast<__nv_bfloat162 *>(out);
      pairs[lane] = __floats2bfloat162_rn(__fmaf_rn(a.x, cs.x, -__fmul_rn(b.x, cs.y)),
                                         __fmaf_rn(a.y, cs.z, -__fmul_rn(b.y, cs.w)));
      pairs[lane + 32] = __floats2bfloat162_rn(__fmaf_rn(a.x, cs.y, __fmul_rn(b.x, cs.x)),
                                              __fmaf_rn(a.y, cs.w, __fmul_rn(b.y, cs.z)));
      pos += step;
      if (pos >= seq) pos -= seq;
    }
    return;
  }
  constexpr int CPR = OUT_N / 8;  // 16 B chunks per output row
  int col0 = SWI ? n0 / 2 : n0;
  if (EPI == 5) {
    // V uses the same vector stores as a plain projection.
    y = qr.v;
    ldy = qr.HK * 128;
    col0 -= (qr.HQ + qr.HK) * 128;
  }
#pragma unroll 4
  for (int c = tid; c < BM * CPR; c += NT) {
    int lrow = c / CPR, ch = c % CPR, grow = m0 + lrow;
    if (grow >= M) continue;
    uint4 v = *reinterpret_cast<const uint4 *>(smem + lrow * SROW + ch * 16);
    *reinterpret_cast<uint4 *>(y + (size_t)grow * ldy + col0 + ch * 8) = v;
  }
}

}  // namespace bf16g
