#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

// The matrix units' tile op on mxfp8 rows: a simdgroup contracts NCH chunks of 64 k of 32 weight rows against up to 8
// activation rows. Lane (fm, f4) of the fragment layout holds weight rows fm + 8 j (j < 4) and, of a chunk, the 16 k
// from 16 f4 on: four tiles of four k, whose contraction slots the activation fragment follows. `acc` is the 16-float
// C fragment: element i < 4 is row fm, column 4 f4 + i; i - 8 is the same 16 columns on.
struct dsv41_nax_rows {
  const device uint4* w[4];
  const device uchar* s[4];
};

struct dsv41_nax_first {
  uint4 q[4];
  uint e[4];
};

// The first chunk's weights, loaded ahead of whatever the caller has to compute before the contraction.
METAL_FUNC dsv41_nax_first dsv41_nax_head(const thread dsv41_nax_rows& r) {
  dsv41_nax_first f;
  for (int j = 0; j < 4; ++j) { f.q[j] = r.w[j][0]; f.e[j] = uint(r.s[j][0]); }
  return f;
}

// Chunk c of the lane's weights is at `w[j][WSTEP c]` (uint4), its scale at `s[j][SSTEP c]`, its 16 activations (two uint4
// of bf16) at `x[XSTEP c]` and the next one.
template <int NCH, int WSTEP, int SSTEP, int XSTEP, bool Ahead = true, typename XP>
METAL_FUNC void dsv41_nax_mxfp8(thread float (&acc)[16], const thread dsv41_nax_rows& r, const thread dsv41_nax_first& f, XP x, bool live) {
  constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, metal::execution_simdgroup> op;
  auto ct_a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto ct_b = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto ct_c = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();
  for (short i = 0; i < 16; ++i) ct_c[i] = acc[i];
  for (short i = 0; i < 8; ++i) ct_a[i] = bfloat(0.0f);
  uint4 q[4], xv[2];
  uint e[4];
  for (int j = 0; j < 4; ++j) { q[j] = f.q[j]; e[j] = f.e[j]; }
  xv[0] = x[0];
  xv[1] = x[1];
  for (int c = 0; c < NCH; ++c) {
    uint4 qn[4], xn[2];
    uint en[4];
    if (Ahead && c + 1 < NCH) {
      for (int j = 0; j < 4; ++j) { qn[j] = r.w[j][WSTEP * (c + 1)]; en[j] = uint(r.s[j][SSTEP * (c + 1)]); }
      xn[0] = x[XSTEP * (c + 1)];
      xn[1] = x[XSTEP * (c + 1) + 1];
    }
    for (int t = 0; t < 4; ++t) {
      if (live) {
        const uint4 xx = xv[t >> 1];
        const uint2 xw = (t & 1) ? uint2(xx.z, xx.w) : uint2(xx.x, xx.y);
        ct_a[0] = as_type<bfloat>(ushort(xw.x & 0xFFFFu));
        ct_a[1] = as_type<bfloat>(ushort(xw.x >> 16));
        ct_a[2] = as_type<bfloat>(ushort(xw.y & 0xFFFFu));
        ct_a[3] = as_type<bfloat>(ushort(xw.y >> 16));
      }
      for (int j = 0; j < 4; ++j) {
        const uint w = t == 0 ? q[j].x : t == 1 ? q[j].y : t == 2 ? q[j].z : q[j].w;
        // e8m0 as 2^(e - 127), times the 2^8 the e4m3 bit placement leaves out; the e4m3 pairs by the half placement, then
        // the scale and the bf16 truncation (exact: three mantissa bits).
        const float sc = as_type<float>(e[j] == 0u ? 0x400000u : (e[j] << 23)) * 256.0f;
        const float2 lo = float2(as_type<half2>(((w << 7) & 0x3F803F80u) | ((w << 8) & 0x80008000u))) * sc;
        const float2 hi = float2(as_type<half2>(((w >> 1) & 0x3F803F80u) | (w & 0x80008000u))) * sc;
        const uint p01 = (as_type<uint>(lo.x) >> 16) | (as_type<uint>(hi.x) & 0xFFFF0000u);
        const uint p23 = (as_type<uint>(lo.y) >> 16) | (as_type<uint>(hi.y) & 0xFFFF0000u);
        ct_b[4 * j + 0] = as_type<bfloat>(ushort(p01 & 0xFFFFu));
        ct_b[4 * j + 1] = as_type<bfloat>(ushort(p01 >> 16));
        ct_b[4 * j + 2] = as_type<bfloat>(ushort(p23 & 0xFFFFu));
        ct_b[4 * j + 3] = as_type<bfloat>(ushort(p23 >> 16));
      }
      op.run(ct_a, ct_b, ct_c);
    }
    if (c + 1 < NCH) {
      if constexpr (Ahead) {
        for (int j = 0; j < 4; ++j) { q[j] = qn[j]; e[j] = en[j]; }
        xv[0] = xn[0];
        xv[1] = xn[1];
      } else {
        for (int j = 0; j < 4; ++j) { q[j] = r.w[j][WSTEP * (c + 1)]; e[j] = uint(r.s[j][SSTEP * (c + 1)]); }
        xv[0] = x[XSTEP * (c + 1)];
        xv[1] = x[XSTEP * (c + 1) + 1];
      }
    }
  }
  for (short i = 0; i < 16; ++i) acc[i] = ct_c[i];
}

// A lane owns 16 consecutive codes.
// Every chunk fits a single quant group. Realign odd 5-bit chunks from
// the high half of the first word, never reading beyond the last word.
struct dsv41_affine_chunk {
  uint4 q;
  bfloat2 sb;
};

template <int Bits, int Group>
METAL_FUNC dsv41_affine_chunk dsv41_load(const device uint* words, const device bfloat* scales,
                                        const device bfloat* biases, uint at) {
  const device uint* p = words + ((at / 16 * Bits) >> 1);
  uint4 q;
  if constexpr (Bits == 8) {
    q = *(const device uint4*)p;
  } else if constexpr (Bits == 4) {
    q = uint4(*(const device uint2*)p, 0u, 0u);
  } else {
    const uint3 v = uint3(*(const device packed_uint3*)p);
    q = uint4(v, 0u);
    if constexpr (Bits == 5) {
      const uint3 odd = (v >> 16) | (uint3(v.yz, 0u) << 16);
      q.xyz = metal::select(v, odd, bool3((at & 16u) != 0));
    }
  }
  return {q, bfloat2(scales[at / Group], biases[at / Group])};
}

template <int Bits>
METAL_FUNC uint4 dsv41_codes4(const thread dsv41_affine_chunk& chunk, int t) {
  const int bit = t * 4 * Bits, wi = bit >> 5, shift = bit & 31;
  uint packed = chunk.q[wi] >> shift;
  if (shift + 4 * Bits > 32) packed |= chunk.q[wi + 1] << (32 - shift);
  return (uint4(packed) >> uint4(0, Bits, 2 * Bits, 3 * Bits)) & ((1u << Bits) - 1u);
}

template <int Bits>
METAL_FUNC float4 dsv41_affine4(const thread dsv41_affine_chunk& chunk, int t) {
  return metal::fma(float4(dsv41_codes4<Bits>(chunk, t)), float4(float(chunk.sb.x)), float4(float(chunk.sb.y)));
}

// in_proj keeps eight activations per lane. Neighbors load adjacent
// output rows, then exchange the packed half each needs from the other.
template <int Bits, int Group, int Width>
METAL_FUNC void dsv41_load_pair(const device uint* words, const device bfloat* scales,
    const device bfloat* biases, uint row, uint t, thread dsv41_affine_chunk* dst) {
  const bool odd = t & 1u;
  const auto chunk = dsv41_load<Bits, Group>(words, scales, biases, (row + (t & 1u)) * Width + (t >> 1) * 16);
  const uint2 lo = chunk.q.xy;
  uint2 hi;
  if constexpr (Bits == 8) hi = chunk.q.zw;
  else if constexpr (Bits == 4 || Bits == 0) hi = chunk.q.yz;
  else hi = (chunk.q.yz >> (8 * Bits - 32)) | (chunk.q.zw << (64 - 8 * Bits));
  const uint2 peer = metal::simd_shuffle_xor(odd ? lo : hi, 1);
  const bfloat2 sb = as_type<bfloat2>(metal::simd_shuffle_xor(as_type<uint>(chunk.sb), 1));
  dst[0] = {uint4(odd ? peer : lo, 0u, 0u), odd ? sb : chunk.sb};
  dst[1] = {uint4(odd ? hi : peer, 0u, 0u), odd ? chunk.sb : sb};
}

// MLX use_qmv_mma switches to bf16 weight fragments at four rows for
// 4-bit and six for the other affine widths. Below it, match the
// vector path's fp32 dequantization.
constexpr bool dsv41_fp32_affine(int bits, int rows) { return rows < (bits == 4 ? 4 : 6); }

// Each 64-wide step is one complete g64 group. Below the bf16 crossover,
// contract centered integer codes once and fold the scale and bias in fp32.
// Other group sizes need a residual fragment for fp32 dequantization.
template <int Bits, int Group, int Width, int Split, int Rows, bool Ahead = Group == 64 || !dsv41_fp32_affine(Bits, Rows), typename XP>
METAL_FUNC void dsv41_nax_affine(thread float (&acc)[16], const device uint* words,
    const device bfloat* scales, const device bfloat* biases, XP x, uint row, uint k, bool live) {
  constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, metal::execution_simdgroup> op;
  auto a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto b = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto c = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a)>, metal::remove_addrspace_t<decltype(b)>, float>();
  constexpr bool fold = Group == 64 && dsv41_fp32_affine(Bits, Rows);
  constexpr bool keep_low = Group != 64 && dsv41_fp32_affine(Bits, Rows);
  constexpr float mid = float((1 << Bits) / 2);
  for (short i = 0; i < 16; ++i) {
    if constexpr (fold) acc[i] = 0.0f;
    else c[i] = 0.0f;
  }
  for (short i = 0; i < 8; ++i) a[i] = bfloat(0.0f);
  constexpr uint step = 64 * Split;
  dsv41_affine_chunk cur[4];
  if constexpr (Ahead) {
    for (int j = 0; j < 4; ++j)
      cur[j] = dsv41_load<Bits, Group>(words, scales, biases, (row + 8 * j) * Width + k);
  }
  #pragma clang loop unroll(disable)
  for (uint base = k; base < Width; base += step) {
    dsv41_affine_chunk next[4];
    if constexpr (Ahead) {
      if (base + step < Width) for (int j = 0; j < 4; ++j)
        next[j] = dsv41_load<Bits, Group>(words, scales, biases, (row + 8 * j) * Width + base + step);
    } else {
      for (int j = 0; j < 4; ++j)
        cur[j] = dsv41_load<Bits, Group>(words, scales, biases, (row + 8 * j) * Width + base);
    }
    float xs = 0.0f;
    bool special = false;
    if constexpr (fold) {
      if (live) for (int t = 0; t < 16; t += 4) {
        const uint p = base + t;
        xs += (float(x[p]) + float(x[p + 1])) + (float(x[p + 2]) + float(x[p + 3]));
      }
      xs += metal::simd_shuffle_xor(xs, 1);
      xs += metal::simd_shuffle_xor(xs, 8);
      // A split affine contribution can turn infinity into inf - inf.
      special = metal::simd_any(!metal::isfinite(xs));
      for (int i = 0; i < 16; ++i) c[i] = 0.0f;
    }
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
      const uint col = base + 4 * t;
      if (live) for (int i = 0; i < 4; ++i) a[i] = x[col + i];
      bfloat residual[16];
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float4 v = fold && !special ? float4(dsv41_codes4<Bits>(cur[j], t)) - mid
                                         : dsv41_affine4<Bits>(cur[j], t);
        for (int i = 0; i < 4; ++i) {
          const bfloat hi = bfloat(v[i]);
          b[4 * j + i] = hi;
          if constexpr (keep_low) residual[4 * j + i] = bfloat(v[i] - float(hi));
        }
      }
      op.run(a, b, c);
      if constexpr (keep_low) {
        // Nonfinite inputs have already contributed with the weight's sign.
        // A zero or opposite-signed residual must not turn infinity into NaN.
        for (int i = 0; i < 4; ++i) if (!metal::isfinite(float(a[i]))) a[i] = bfloat(0.0f);
        for (int i = 0; i < 16; ++i) b[i] = residual[i];
        op.run(a, b, c);
      }
    }
    if constexpr (fold) {
      // B is distributed by weight row, C by groups of four columns.
      // Lanes differing in bits 0 and 3 hold identical scale/bias pairs.
      const uint f4 = (k >> 4) & 3;
      #pragma unroll
      for (int block = 0; block < 2; ++block) {
        const uint meta = as_type<uint>(cur[2 * block + (f4 >> 1)].sb);
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
          const ushort src = ((f4 & 2) << 2) | ((f4 & 1) << 4) | (t << 1);
          const float2 sb = float2(as_type<bfloat2>(metal::simd_shuffle(meta, src)));
          const int i = 8 * block + t;
          acc[i] += special ? c[i] : metal::fma(sb.x, c[i], (sb.x * mid + sb.y) * xs);
        }
      }
    }
    if constexpr (Ahead) {
      if (base + step < Width) for (int j = 0; j < 4; ++j) cur[j] = next[j];
    }
  }
  if constexpr (!fold) for (short i = 0; i < 16; ++i) acc[i] = c[i];
}
