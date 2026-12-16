// A threadgroup shares a 64-column weight panel across 128 sorted rows.
// Two panels let the producer reuse the previous slot with one barrier per group.
constexpr int BN = 64, SM = 16, pitch = GS + 16;
constexpr int V = 32;
const uint K = xq_shape[1], N = w_shape[1], groups = K / GS;
const uint cols = (N + BN - 1) / BN;
const uint2 pos = threadgroup_position_in_grid.xy;
const uint t = pos.y / cols * GX + pos.x;
if (t >= tile_count[0]) return;
const uint4 tile = ((const device uint4*)tiles)[t];
const uint n = (pos.y % cols) * BN;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint m = sg * SM, row = tile.x + m;
const uint tid = sg * 32 + lane;
const uint wr = tid / (GS / V), wk = (tid % (GS / V)) * V;
const size_t base = size_t(tile.y) * N;
const device uint* wp = w + (base + min(n + wr, N - 1)) * (K / 32 * BITS) + wk / 32 * BITS;
const size_t sb = (base + min(n + tid, N - 1)) * groups;
threadgroup int8_t W[2][BN][pitch];
threadgroup bfloat16_t S[2][BN], B[2][BN];

const uint fm = ((lane >> 1) & 3) + (lane >> 4) * 4;
const uint fn = (lane & 1) + 2 * ((lane >> 3) & 1);
constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    SM, BN, GS, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
tensor<device int8_t, dextents<int, 2>, tensor_inline> A(
    (device int8_t*)xq, dextents<int, 2>(int(K), xq_shape[0]));
auto a0 = A.template slice<GS, SM>(0, 0);
using Ext = metal::extents<int, GS, BN>;
using Right = metal::tensor<threadgroup int8_t, Ext, metal::tensor_inline>;
auto C = op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(a0)>, Right, int32_t>();
float4 acc[2][4] = {};
#pragma clang loop unroll(disable)
for (uint g = 0; g <= groups; ++g) {
  const uint store = g & 1, current = store ^ 1;
  if (g && m < tile.z) {
    auto a = A.template slice<GS, SM>(int((g - 1) * GS), int(row));
    if constexpr (GS == 64) {
      auto bT = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
      // Each lane owns four adjacent bytes per 8 by 16 subtile.
      thread uint* raw = (thread uint*)&bT;
#pragma unroll
      for (uint i = 0; i < GS / 16; ++i) {
#pragma unroll
        for (uint j = 0; j < BN / 8; ++j)
          raw[i * (BN / 8) + j] = *(threadgroup uint*)&W[current][fm + 8*j][i*16 + 4*fn];
      }
      op.run(a, bT, C);
    } else {
      Right bT(&W[current][0][0], Ext(), metal::array<int, 2>{1, pitch});
      op.run(a, bT, C);
    }
    float2 ar[2];
#pragma unroll
    for (uint r = 0; r < 2; ++r)
      ar[r] = ((const device float2*)xs)[(row + fm + r * 8) * groups + g - 1];
#pragma unroll
    for (uint c = 0; c < 4; ++c) {
      const uint d = 4 * fn + 16 * c;
      const float4 sv = float4(*(threadgroup vec<bfloat16_t, 4>*)(S[current] + d));
      float4 bv = float4(*(threadgroup vec<bfloat16_t, 4>*)(B[current] + d));
      if constexpr (BITS == 8) bv = fma(float4(128.0f), sv, bv);
#pragma unroll
      for (uint r = 0; r < 2; ++r) {
        const uint i = c * 8 + r * 4;
        const float4 dot = float4(C[i], C[i+1], C[i+2], C[i+3]);
        float4 f = fma(sv, dot, bv * ar[r].y);
        if (ar[r].x < 0) f *= 0x1p-64f;
        acc[r][c] = fma(float4(fabs(ar[r].x)), f, acc[r][c]);
      }
    }
  }
  if (g == groups) break;
  if (wr < BN) {
    const device uint* p = wp + g * (GS / 32 * BITS);
    uint words[V / 4];
    if constexpr (BITS == 2) {
#pragma unroll
      for (uint j = 0; j < V / 16; ++j) {
        const uint a = p[j];
#pragma unroll
        for (uint h = 0; h < 4; ++h) words[4*j+h] = (a >> (2*h)) & 0x03030303u;
      }
    } else if constexpr (BITS == 3) {
      // Expand four 6-bit pairs into bytes, then split their even and odd fields.
      const packed_uint3 raw = *(const device packed_uint3*)p;
      const uint fields[4] = {raw.x, (raw.x >> 24) | (raw.y << 8),
                              (raw.y >> 16) | (raw.z << 16), raw.z >> 8};
#pragma unroll
      for (uint h = 0; h < 4; ++h) {
        uint a = fields[h];
        a = (a & 0xfffu) | ((a & 0xfff000u) << 4);
        a = (a & 0x003f003fu) | ((a & 0x0fc00fc0u) << 2);
        words[h] = a & 0x07070707u;
        words[4+h] = (a >> 3) & 0x07070707u;
      }
    } else {
#pragma unroll
      for (uint j = 0; j < V / 4; ++j) {
        const uint bit = j * 4 * BITS;
        uint a = p[bit / 32] >> (bit % 32);
        if (bit % 32 + 4 * BITS > 32) a |= p[bit / 32 + 1] << (32 - bit % 32);
        uint f = 0;
#pragma unroll
        for (uint h = 0; h < 4; ++h)
          f |= ((a >> (BITS*h)) & ((1u << BITS) - 1)) << (8*h);
        words[j] = BITS == 8 ? f ^ 0x80808080u : f;
      }
    }
    if (tid < BN) {
      S[store][tid] = scales[sb + g];
      B[store][tid] = biases[sb + g];
    }
#pragma unroll
    for (uint h = 0; h < V / 16; ++h)
      *(threadgroup uint4*)(W[store][wr] + wk + 16*h) =
          uint4(words[h*4], words[h*4+1], words[h*4+2], words[h*4+3]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
#pragma unroll
for (uint r = 0; r < 2; ++r) if (m + fm + 8*r < tile.z) {
  device bfloat16_t* dst = y + size_t(row + fm + 8*r) * N;
#pragma unroll
  for (uint c = 0; c < 4; ++c) {
    const uint d = n + 4*fn + c*16;
    if constexpr (FULL) {
      *(device vec<bfloat16_t, 4>*)(dst + d) = vec<bfloat16_t, 4>(acc[r][c]);
    } else {
#pragma unroll
      for (uint h = 0; h < 4; ++h) if (d + h < N) dst[d+h] = bfloat16_t(acc[r][c][h]);
    }
  }
}
