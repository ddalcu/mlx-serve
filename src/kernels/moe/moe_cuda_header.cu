#include "mlx/backend/cuda/device/binary_ops.cuh"
#include "mlx/backend/cuda/device/unary_ops.cuh"
#ifndef MSV_AFFINE4
#include "mlx/backend/cuda/device/row_dot_ops.cuh"
#else
#include <cooperative_groups/reduce.h>
#include <cuda/std/type_traits>

namespace mlx::core::cu {
template <typename T>
__device__ __forceinline__ T moe_sigmoid(T x, const T* table) {
  unsigned short bits;
  memcpy(&bits, &x, sizeof(bits));
  return table[bits];
}

// MLX gather_qmv keeps sixteen narrow sums per lane and widens only for the final reduction.
template <int K, int GROUP, typename Warp, typename T>
__device__ __forceinline__ T q4_dot(Warp warp, const T* x, const uint32_t* w, const T* sc, const T* bi, int64_t row) {
  namespace cg = cooperative_groups;
  constexpr bool bf = cuda::std::is_same_v<T, __nv_bfloat16>;
  using Pair = cuda::std::conditional_t<bf, __nv_bfloat162, __half2>;
  constexpr int values = 16;
  Pair sums[values / 2];
  #pragma unroll
  for (auto& sum : sums) sum = Pair(T(0.f), T(0.f));
  #pragma unroll 4
  for (int base = 0; base < K; base += 32 * values) {
    const int k = base + values * warp.thread_rank();
    if (k >= K) continue;
    const auto words = load_vector<2>(w + row * (K / 8), k / values);
    const int64_t group = row * (K / GROUP) + k / GROUP;
    const Pair s(sc[group], sc[group]), b(bi[group], bi[group]);
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      const auto v = load_vector<4>(reinterpret_cast<const Pair*>(x + k), i);
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const unsigned byte = (words[i] >> (8 * j)) & 255u;
        // Put both nibbles in the mantissas at unit spacing, then subtract the exponent bias.
        const unsigned bias = bf ? 0x43004300u : 0x64006400u;
        const unsigned bits = bias | ((byte | (byte << 12)) & 0x000f000fu);
        Pair packed, zero;
        memcpy(&packed, &bits, sizeof(bits));
        memcpy(&zero, &bias, sizeof(bias));
        const auto codes = __hsub2(packed, zero);
        const auto dq = __hfma2(codes, s, b);
        sums[i * 4 + j] = __hfma2(v[j], dq, sums[i * 4 + j]);
      }
    }
  }
  float sum = 0.f;
  #pragma unroll
  for (const auto& pair : sums) {
    sum += __low2float(pair);
    sum += __high2float(pair);
  }
  return T(cg::reduce(warp, sum, cg::plus<float>{}));
}
}
#endif
