// MXFP8 (e4m3, one ue8m0 scale per 32 along K) tensor-core GEMM with f32 accumulation, compute capability 12.x.
#include <cuda_bf16.h>

namespace fp8g {

__device__ __forceinline__ unsigned smem_u32(const void *p) { return static_cast<unsigned>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void cp16(unsigned dst, const void *src, bool pred) {
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(pred ? 16 : 0));
}
__device__ __forceinline__ void cp8(unsigned dst, const void *src, bool pred) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(dst), "l"(src), "r"(pred ? 8 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ void ldsm_x4(unsigned addr, unsigned &r0, unsigned &r1, unsigned &r2, unsigned &r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ unsigned ld_smem(unsigned addr) {
  unsigned v;
  asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(addr));
  return v;
}
// The low byte of sa scales a row of A (lanes 4q and 4q+1: rows q and q+8), that of sb a column of B (lane 4q: column q).
__device__ __forceinline__ void mma(float *c, const unsigned *a, const unsigned *b, unsigned sa, unsigned sb) {
  asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {0,0}, {%11}, {0,0};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb));
}
// Byte offset of 16 B chunk c in 64 B row r. XOR spreads ldmatrix's eight rows over eight bank groups.
__device__ __forceinline__ unsigned swz(int r, int c) { return r * 64 + ((c ^ ((r >> 1) & 3)) << 4); }

constexpr int BK = 64, CH = 4;  // bytes and 16 B chunks of a row per stage: two k32 steps
constexpr int LT = 256;                 // threads that load a stage
constexpr int SK = 8;                   // stages one 16 B chunk of scales lasts

template <int BM, int BN, int STAGES> struct Smem {
  static constexpr int A = BM * BK, STAGE = (BM + BN) * BK, SCALE = (BM + BN) * 16, BYTES = STAGES * STAGE + 2 * SCALE;
};

// e4m3 rows and their ue8m0 scales, one per 32. K is a multiple of 256, the first piece of two one of 512.
struct Rows {
  const unsigned char *q, *s, *q2, *s2;
};

// One BM x BN tile of x [M, K] @ w [N, K]^T into acc, by WARPS_M x WARPS_N warps. x's first K0 columns are its first
// piece. Row r of the tile's weights is global row wrow(r).
template <int BM, int BN, int WARPS_M, int WARPS_N, int STAGES, int FM, int FN, class WRow>
__device__ __forceinline__ void tile(float (&acc)[FM][FN][4], const Rows &x, const Rows &w, int M, int K, int K0, int m0,
                                     unsigned char *smem, WRow wrow) {
  using S = Smem<BM, BN, STAGES>;
  constexpr int NT = WARPS_M * WARPS_N * 32, WM = BM / WARPS_M, WN = BN / WARPS_N;
  static_assert(FM == WM / 16 && FN == WN / 8 && FN % 2 == 0, "fragments");
  constexpr int A_CH = BM * CH / LT, B_CH = BN * CH / LT;
  static_assert(NT >= LT && BM * CH % LT == 0 && BN * CH % LT == 0, "chunk split");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp / WARPS_N, wn = warp % WARPS_N;
  const unsigned sbase = smem_u32(smem), scbase = sbase + STAGES * S::STAGE;
  const int KT = K / BK, KS = K / 32;

  // This thread's 16 B chunks, fixed across stages: chunk tid % CH of rows tid / CH + 64 i (LT / CH = 64).
  // Everything else is a constant offset from one pointer per side: registers are what this loop is short of.
  constexpr int STEP = LT / CH;
  const int ch = tid % CH, r0 = tid / CH;
  const unsigned off = swz(r0, ch);
  size_t xstep = (size_t)STEP * K0;
  const size_t wstep = (size_t)(wrow(STEP) - wrow(0)) * K;
  const unsigned char *xp = x.q + (size_t)(m0 + r0) * K0 + ch * 16, *wp = w.q + (size_t)wrow(r0) * K + ch * 16;
  auto load_stage = [&](int kt, int slot) {
    if (kt * BK == K0) xp = x.q2 + (size_t)(m0 + r0) * (K - K0) + ch * 16, xstep = (size_t)STEP * (K - K0);
    if (tid >= LT) return;
    const unsigned s = sbase + slot * S::STAGE + off;
#pragma unroll
    for (int i = 0; i < A_CH; i++) cp16(s + i * STEP * BK, xp + i * xstep, m0 + r0 + i * STEP < M);
#pragma unroll
    for (int i = 0; i < B_CH; i++) cp16(s + S::A + i * STEP * BK, wp + i * wstep, true);
    xp += BK;
    wp += BK;
  };
  auto load_scales = [&](int sc) {
    if (sc * SK >= KT) return;
    const unsigned s = scbase + (sc & 1) * S::SCALE;
#pragma unroll 1
    for (int r = tid; r < BM + BN; r += NT) {
      const bool ok = r >= BM || m0 + r < M;
      const size_t g = r >= BM ? wrow(r - BM) : ok ? m0 + r : 0;
      const unsigned char *from = r >= BM ? w.s + g * KS + sc * 16 : sc * 512 < K0 ? x.s + g * (K0 / 32) + sc * 16 : x.s2 + g * ((K - K0) / 32) + sc * 16 - K0 / 32;
      if (K % 512 == 0) {
        cp16(s + r * 16, from, ok);
      } else {  // rows of scales lie 8 bytes off a 16 B boundary, and the last load is half a chunk
        cp8(s + r * 16, from, ok);
        cp8(s + r * 16 + 8, from + 8, ok && sc * 512 + 256 < K);
      }
    }
  };

  const int a_row = wm * WM + (lane & 15), b_row = wn * WN + (lane & 7) + ((lane >> 4) << 3);
  const unsigned ao[2] = {swz(a_row, lane >> 4), swz(a_row, 2 + (lane >> 4))};
  const unsigned bo[2] = {S::A + swz(b_row, (lane >> 3) & 1), S::A + swz(b_row, 2 + ((lane >> 3) & 1))};
  const unsigned sao = scbase + (wm * WM + (lane >> 2) + ((lane & 1) << 3)) * 16, sbo = scbase + (BM + wn * WN + (lane >> 2)) * 16;
  unsigned af[2][FM][4], bf[2][FN][2], sa[FM], sb[FN];
  auto load_frags = [&](int buf, unsigned s) {
#pragma unroll
    for (int i = 0; i < FM; i++) ldsm_x4(s + ao[buf] + i * 16 * BK, af[buf][i][0], af[buf][i][1], af[buf][i][2], af[buf][i][3]);
#pragma unroll
    for (int j = 0; j < FN; j += 2) ldsm_x4(s + bo[buf] + j * 8 * BK, bf[buf][j][0], bf[buf][j][1], bf[buf][j + 1][0], bf[buf][j + 1][1]);
  };
  auto mul = [&](int buf) {
#pragma unroll
    for (int j = 0; j < FN; j++)
#pragma unroll
      for (int i = 0; i < FM; i++) mma(acc[i][j], af[buf][i], bf[buf][j], sa[i], sb[j]);
#pragma unroll
    for (int i = 0; i < FM; i++) sa[i] >>= 8;
#pragma unroll
    for (int j = 0; j < FN; j++) sb[j] >>= 8;
  };

  load_scales(0);
  load_scales(1);
#pragma unroll
  for (int s = 0; s < STAGES - 1; s++) {
    load_stage(s, s);
    cp_commit();
  }
  cp_wait<STAGES - 2>();
  __syncthreads();
  load_frags(0, sbase);
  int rslot = 0, wslot = STAGES - 1;
#pragma unroll 1
  for (int kt = 0; kt < KT; kt++) {
    if (!(kt & 1)) {  // the next four k32 steps' scales, one byte each
      const unsigned s = ((kt / SK) & 1) * S::SCALE + (kt % SK) * 2;
#pragma unroll
      for (int i = 0; i < FM; i++) sa[i] = ld_smem(sao + s + i * 256);
#pragma unroll
      for (int j = 0; j < FN; j++) sb[j] = ld_smem(sbo + s + j * 128);
    }
    // Step 0, with step 1's fragments on their way; the slot read last goes back to the loader.
    load_frags(1, sbase + rslot * S::STAGE);
    if (kt && kt % SK == 0) load_scales(kt / SK + 1);
    if (kt + STAGES - 1 < KT) load_stage(kt + STAGES - 1, wslot);
    cp_commit();
    wslot = wslot + 1 == STAGES ? 0 : wslot + 1;
    mul(0);
    // Step 1, with the next stage's first fragments on their way.
    cp_wait<STAGES - 2>();
    __syncthreads();
    rslot = rslot + 1 == STAGES ? 0 : rslot + 1;
    if (kt + 1 < KT) load_frags(0, sbase + rslot * S::STAGE);
    mul(1);
  }
  cp_wait<0>();
  __syncthreads();
}

// Four values of an f32 or bf16 stream.
__device__ __forceinline__ float4 load4(const float *p) { return *reinterpret_cast<const float4 *>(p); }
__device__ __forceinline__ float4 load4(const __nv_bfloat16 *p) {
  const uint2 u = *reinterpret_cast<const uint2 *>(p);
  const auto *b = reinterpret_cast<const __nv_bfloat16 *>(&u);
  return make_float4(b[0], b[1], b[2], b[3]);
}
__device__ __forceinline__ void store4(float *p, float4 v) { *reinterpret_cast<float4 *>(p) = v; }
__device__ __forceinline__ void store4(__nv_bfloat16 *p, float4 v) {
  uint2 u;
  auto *b = reinterpret_cast<__nv_bfloat162 *>(&u);
  b[0] = __floats2bfloat162_rn(v.x, v.y), b[1] = __floats2bfloat162_rn(v.z, v.w);
  *reinterpret_cast<uint2 *>(p) = u;
}

// f32 pair to e4m3 pair, and an amax to its block's ue8m0 scale, rounded as MLX's fp_quantize rounds them.
__device__ __forceinline__ unsigned short e4m3x2(float lo, float hi) {
  unsigned short v;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(v) : "f"(hi), "f"(lo));
  return v;
}
__device__ __forceinline__ unsigned ue8m0(float a) {
  unsigned short v;
  asm("cvt.rp.satfinite.ue8m0x2.f32 %0, 0.0, %1;" : "=h"(v) : "f"(a));
  return v & 0xff;
}
// 32 values to 32 e4m3 bytes and the scale they share.
template <class T> __device__ __forceinline__ unsigned quantize32(const T *v, unsigned *q) {
  float m = 0, f[32];
#pragma unroll
  for (int i = 0; i < 32; i++) f[i] = (float)v[i], m = fmaxf(m, fabsf(f[i]));
  const unsigned s = ue8m0(m / 448.0f);
  const float inv = 1.0f / (s ? __uint_as_float(s << 23) : __uint_as_float(0x00400000));
#pragma unroll
  for (int i = 0; i < 8; i++) q[i] = e4m3x2(f[4 * i] * inv, f[4 * i + 1] * inv) | (unsigned)e4m3x2(f[4 * i + 2] * inv, f[4 * i + 3] * inv) << 16;
  return s;
}

// Fragment (i, j) of acc: c0, c1 at row 16 i + lane / 4, columns 8 j + 2 (lane % 4) + {0, 1}; c2, c3 eight rows below.
// A tile below column P is staged as bf16, its rows ROW bytes apart, and `emit(m0, n0)` writes it out. The rest are F
// gates, then F ups: silu(gate) * up leaves as MXFP8, q [M, F] and qs [M, F / 32]; sig is sigmoid of every bf16.
// GROUP_N column tiles run at a time over all rows, so their weights stay in L2.
template <int BN> constexpr int ROW = BN * 2 + 16;

template <int BM, int BN, int WARPS_M, int WARPS_N, int STAGES, int GROUP_N, bool SITU = false, class Emit>
__device__ __forceinline__ void gemm(const Rows &x, const Rows &w, const __nv_bfloat16 *sig,
                                     unsigned char *__restrict__ q8, unsigned char *__restrict__ qs, int M, int P, int F, int K, int K0, int block,
                                     unsigned char *smem, Emit emit) {
  constexpr int WM = BM / WARPS_M, WN = BN / WARPS_N, FM = WM / 16, FN = WN / 8, NT = WARPS_M * WARPS_N * 32, ROW = fp8g::ROW<BN>;
  static_assert(BM * ROW <= Smem<BM, BN, STAGES>::BYTES && BN % 64 == 0, "the staged tile fits");
  const int tm = (M + BM - 1) / BM, tn = (P + 2 * F) / BN, per = GROUP_N * tm, g = block / per, r = block % per, gn = min(GROUP_N, tn - g * GROUP_N);
  const int m0 = r / gn * BM, n0 = (g * GROUP_N + r % gn) * BN, f0 = (n0 - P) / 2, tid = threadIdx.x;
  const int lane = tid & 31, wm = (tid >> 5) / WARPS_N, wn = (tid >> 5) % WARPS_N;
  const bool glu = n0 >= P;
  float acc[FM][FN][4] = {};
  // Eight gate rows alternate with eight up rows, so each lane owns both factors.
  tile<BM, BN, WARPS_M, WARPS_N, STAGES>(acc, x, w, M, K, K0, m0, smem, [=](int r) { return glu ? P + f0 + (r >> 4) * 8 + (r & 7) + ((r >> 3) & 1) * F : n0 + r; });
  if (!glu) {
#pragma unroll
    for (int i = 0; i < FM; i++)
#pragma unroll
      for (int j = 0; j < FN; j++)
#pragma unroll
        for (int p = 0; p < 2; p++)
          *reinterpret_cast<__nv_bfloat162 *>(smem + (wm * WM + i * 16 + (lane >> 2) + 8 * p) * ROW + (wn * WN + j * 8 + (lane & 3) * 2) * 2) = __floats2bfloat162_rn(acc[i][j][2 * p], acc[i][j][2 * p + 1]);
    __syncthreads();
    emit(m0, n0);
    return;
  }
  auto act = [&](float a, float b) {
    if (SITU) return __float2bfloat16(100.0f * tanhf(b * 0.25f) / (1.0f + expf(-b)) * tanhf(a * 0.04f));
    const __nv_bfloat16 t = __float2bfloat16(a);
    return __float2bfloat16(__bfloat162float(__float2bfloat16(__bfloat162float(t) * __bfloat162float(sig[*reinterpret_cast<const unsigned short *>(&t)]))) * __bfloat162float(__float2bfloat16(b)));
  };
#pragma unroll
  for (int i = 0; i < FM; i++)
#pragma unroll
    for (int j = 0; j < FN; j += 2)
#pragma unroll
      for (int p = 0; p < 2; p++) {
        auto *o = reinterpret_cast<__nv_bfloat16 *>(smem + (wm * WM + i * 16 + (lane >> 2) + 8 * p) * ROW) + (wn * WN + j * 8) / 2 + (lane & 3) * 2;
        o[0] = act(acc[i][j][2 * p], acc[i][j + 1][2 * p]);
        o[1] = act(acc[i][j][2 * p + 1], acc[i][j + 1][2 * p + 1]);
      }
  __syncthreads();
  constexpr int BLK = BN / 64;  // scales per row
#pragma unroll 2
  for (int c = tid; c < BM * BLK; c += NT) {
    const int row = c / BLK, b = c % BLK;
    if (m0 + row >= M) break;
    unsigned q[8];
    qs[(size_t)(m0 + row) * (F / 32) + f0 / 32 + b] = quantize32(reinterpret_cast<const __nv_bfloat16 *>(smem + row * ROW) + b * 32, q);
    auto *o = reinterpret_cast<uint4 *>(q8 + (size_t)(m0 + row) * F + f0 + b * 32);
    o[0] = make_uint4(q[0], q[1], q[2], q[3]);
    o[1] = make_uint4(q[4], q[5], q[6], q[7]);
  }
}

}  // namespace fp8g
