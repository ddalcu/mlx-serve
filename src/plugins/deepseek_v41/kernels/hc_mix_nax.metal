// Split-weight HC mix after Sushi's sushi_hc_mix_nax. Transposed fragments keep the weight loads contiguous.
// The SIMD groups split K. Each owns a 16-row by 32-column product with eight unused columns.
constexpr int K = 20480, M = 24, NSG = 16, STRIPE = K / NSG;
const int L = x_shape[0], first = int(threadgroup_position_in_grid.x) * 16;
const ushort lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int row = ((lane >> 2) & 4) | ((lane >> 1) & 3);
const int col = 4 * (((lane >> 2) & 2) | (lane & 1));
const int ra = min(first + row, L - 1), rb = min(first + row + 8, L - 1);
constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, 16, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
auto a = op.template get_left_input_cooperative_tensor<bfloat, half, float>();
auto hi = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
auto lo = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
auto c = op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(a)>, metal::remove_addrspace_t<decltype(hi)>, float>();
#pragma clang loop unroll(full)
for (int i = 0; i < 16; ++i) c[i] = 0.0f;
auto residual = c;
float2 ss = 0.0f;
for (int step = 0; step < STRIPE; step += 16) {
  const int k = sg * STRIPE + step + col;
  const bfloat4 u = *(const device bfloat4*)(x + ra * K + k);
  const bfloat4 v = *(const device bfloat4*)(x + rb * K + k);
  #pragma clang loop unroll(full)
  for (int j = 0; j < 4; ++j) {
    a[j] = u[j];
    a[j + 4] = v[j];
    const float2 t = float2(float(u[j]), float(v[j]));
    ss = metal::fma(t, t, ss);
  }
  #pragma clang loop unroll(full)
  for (int i = 0; i < 4; ++i) {
    // The high half retains headroom for large weights. The residual gets 1024x scaling.
    const float4 f = i == 3 ? float4(0) : *(const device float4*)(fn + (row + i * 8) * K + k) * 32.0f;
    const half4 top = half4(f);
    const half4 rem = half4((f - float4(top)) * 32.0f);
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
      hi[4 * i + j] = top[j];
      lo[4 * i + j] = rem[j];
    }
  }
  op.run(a, lo, residual);
  op.run(a, hi, c);
}
ss += metal::simd_shuffle_xor(ss, ushort(1));
ss += metal::simd_shuffle_xor(ss, ushort(8));
threadgroup float dots[NSG][16][M], squares[NSG][16];
#pragma clang loop unroll(full)
for (int i = 0; i < 16; ++i) {
  const int j = i / 8 * 16 + col + i % 4;
  if (j < M) dots[sg][row + (i / 4 % 2) * 8][j] = c[i] + residual[i] * (1.0f / 32.0f);
}
if (col == 0) {
  squares[sg][row] = ss.x;
  squares[sg][row + 8] = ss.y;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int i = int(thread_index_in_threadgroup); i < 16 * M; i += 32 * NSG) {
  const int r = i / M, j = i % M;
  if (first + r < L) {
    // Pairwise reduction over the K stripes.
    float2 sums[NSG];
    #pragma clang loop unroll(full)
    for (int g = 0; g < NSG; ++g) sums[g] = float2(dots[g][r][j], squares[g][r]);
    #pragma clang loop unroll(full)
    for (int step = 1; step < NSG; step *= 2) {
      #pragma clang loop unroll(full)
      for (int g = 0; g < NSG; g += 2 * step) sums[g] += sums[g + step];
    }
    const float dot = sums[0].x, sq = sums[0].y;
    z[first * M + i] = (dot * (1.0f / 32.0f)) * metal::precise::rsqrt(sq / float(K) + eps[0]) * scale[j] + base[j];
  }
}

